### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    #! format: off
    return quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
    #! format: on
end

# ╔═╡ ae4cb95e-9c2b-11f1-b71e-69c35553de00
begin
    using Pkg
    # Point this at the ACE project (the directory holding ACE's Project.toml),
    # not at this script's parent: the project must resolve Gen, GenRFS and ACE.
    Pkg.activate(joinpath(@__DIR__, ".."))
    
    using Gen
    using Luxor
    using PlutoUI
    using Random
    using Printf
    using DelimitedFiles
    using CodecZlib  
    using Revise
    
    using GenRFS
    using ACE
end

# ╔═╡ 8b1f4e60-2a9d-4c73-b5e8-1f7a3c9d0e42
html"""
<style>
    @media screen {
        main {
            margin: 0 auto;
            max-width: 3000px;
            padding-left: max(100px, 10%);
            padding-right: max(100px, 10%);
        }
    }
	pluto-output {
    font-size: 1.2em; /* Adjust base text size */
    font-family: "Inter";
	}

pluto-output h1 {
    font-size: 2.5rem; /* Adjust header sizes */
	font-family: "Inter";
}

pluto-output h2 {
    font-size: 3.0rem;
}

cm-editor .cm-scroller,
.cm-editor .cm-content {
    font-family: "Fira Code", monospace !important;
    font-size: 18px !important; /* Adjust size here */
}
</style>
"""

# ╔═╡ 2a00b05f-4baf-4af5-91fc-00b99a5ac370
md"""
# Wagner visual-search trial

Variant of `mot_trial.jl` that runs on a trial of the Wagner et al. (2023)
visual-search dataset (`data/vs/wagner/data/dat_cond1.csv`) instead of a
recorded MOT trajectory. The search display is static: targets are rectangles
with a gap, distractors are gapless diagonal rectangles, all in degrees.

The world model is still used for the graphics model (receptive-field
rendering) and as the motion prior handed to perception; only `gt_states` is
replaced by the reconstructed, held display.
"""

# ╔═╡ 135afeb1-d2cf-457c-81eb-35affdeedb8a
md"""
## Configuration

`data_path` is the released Wagner table (columns: 1 participant, 30 trial,
31-48 `stim_x` degrees, 49-66 `stim_y` degrees, 23 `gap_easy`, 24
`gap_difficult`). `participant` and `trial` select one trial; `arena` is the
visual field width in degrees; `n_frames` holds the static display for that
many model steps at `step_hz`.
"""

# ╔═╡ 5e85800e-df74-4260-8699-fa1988e7e0b1
config = (
    data_path = abspath(@__DIR__, "..", "data", "vs", "wagner", "data", "dat_cond1.csv"),
    participant = 1,
    trial = 1,
    arena = 60,          # visual field width, degrees
    stim_scale = 2.75,    # magnification of the stimulus array (k; 1 = published geometry)
    ppd = 16.0,          # canvas points per degree in the snapshots
    ntarget = 1,
    particles = 15,
    n_frames = 30,        # static search display held for this many model steps
    step_hz = 12.5,
    traj = 1,            # kept for the snapshot file name
)

# ╔═╡ cf3a05ac-1306-46ef-a4d8-c570b2a8b83b
md"""
## Load the Wagner trial

`dat_cond1.csv` is the released Wagner et al. (2023) table: one row per gaze
shift, 66 columns, no header. `load_wagner_trial` filters on `participant` and
`trial`, then reads the 18 item slots (`stim_x` = columns 31-48, `stim_y` =
49-66, 1-based; NaN marks an empty slot).

The search array is static, so `gt_states` repeats a single scene. Targets are
axis-aligned rectangles with a gap on a long side; distractors are gapless
rectangles on a diagonal. Coordinates are kept in degrees, so `arena` is set in
degrees too.
"""

# ╔═╡ 3c7d9a10-8b2e-4c5d-9f1a-6d0b8e2c4a73
md"""
## Trial loader
"""

# ╔═╡ 9e4a2b71-5c6f-4d38-a0b9-7f1c3e5d8b26
begin
    # Rectangle / gap geometry in degrees (Wagner et al. 2023, pp. 3-4).
    RECT_LONG  = 0.69
    RECT_SHORT = 0.23
    RECT_THICK = 0.03
    GAP_EASY   = 0.08
    GAP_DIFF   = 0.05
    # Reported gap side (1 lower, 2 upper, 3 left, 4 right) -> (theta,
    # gap_direction) in the convention of `LandoltC`: theta is the rotation of
    # the long axis away from vertical, gap_direction 0 faces left and pi faces
    # right (pi/2 down, 3pi/2 up). A gap on a long edge therefore requires the
    # long axis to be horizontal, i.e. theta = pi/2; a gap on a short end
    # requires it to be vertical.
    SIDE_DIR = ((pi / 2, 0.0),          # lower
                (pi / 2, Float64(pi)),  # upper
                (0.0, 0.0),             # left
                (0.0, Float64(pi)))     # right

    function load_wagner_trial(path, participant, trial)
        rows = Vector{Vector{Float64}}()
        for line in eachline(path)
            isempty(strip(line)) && continue
            v = [something(tryparse(Float64, strip(s)), NaN) for s in split(line, ',')]
            (v[2] == participant && v[30] == trial) && push!(rows, v)
        end
        isempty(rows) && error("no rows for participant $participant, trial $trial")
        r = rows[1]
        items = NamedTuple[]
        for slot in 0:17
            x = r[31 + slot]
            y = r[49 + slot]
            (isnan(x) || isnan(y)) && continue
            role = slot == 0 ? :easy_target :
                   slot == 1 ? :difficult_target :
                   slot < 10 ? :easy_distractor : :difficult_distractor
            push!(items, (slot = slot + 1, role = role, x = x, y = y))
        end
        (gap_easy = r[23], gap_difficult = r[24], items = items)
    end

    # `k` magnifies the stimulus array in world units. It is a similarity, so
    # the published geometry is recovered by dividing human gaze in degrees by
    # `k`; `k = 1` reproduces the table as published.
    function build_scene(t; k::Float64 = 1.0)
        objs = Object[]
        for it in t.items
            if it.role in (:easy_target, :difficult_target)
                easy = it.role === :easy_target
                side = easy ? t.gap_easy : t.gap_difficult
                gw = k * (easy ? GAP_EASY : GAP_DIFF)
                theta, _ = SIDE_DIR[clamp(round(Int, side), 1, 4)]
                gap_dir = 0.0
                push!(objs, ACE.LandoltC(S2V(k * it.x, k * it.y), theta,
                                         k * RECT_LONG, k * RECT_SHORT,
                                         gw, gap_dir, k * RECT_THICK))
                println("Target at index: $(length(objs))")
                display(objs[end])
            else
                theta = isodd(it.slot) ? pi / 4 : 3pi / 4
                push!(objs, ACE.LandoltC(S2V(k * it.x, k * it.y), theta,
                                         k * RECT_LONG, k * RECT_SHORT,
                                         0.0, 0.0, k * RECT_THICK))
            end
        end
        WorldState(objs)
    end
end

# ╔═╡ 5d0f462b-2555-434e-959a-b93b76d08ad4
begin
    trial = load_wagner_trial(config.data_path, config.participant, config.trial)
    scene = build_scene(trial; k = config.stim_scale)
    gt_states = fill(scene, config.n_frames)
    time = length(gt_states)
    step_hz = config.step_hz
    @show config.participant config.trial length(trial.items) length(scene.objects)
end

# ╔═╡ a39ed78b-8d8d-45d7-ac01-c8fb7a468926
md"""
## World model and graphics

`BrownianVel` is kept as the motion prior (its `dimensions` set the arena used
by out-of-bounds reflection in the generative model, not by the recorded
trajectory). The graphics model is unchanged from `fixation.jl`.
"""

# ╔═╡ a3f563da-6435-4148-b76f-add056cd4074
begin
    # `k` is a similarity on the published geometry: the prior standard
    # deviation, edges, stroke and gap sizes all scale with the display.
    # Without it the prior cannot cover the rendered stimuli and every
    # particle settles on the largest permitted shape.
    k = Float64(config.stim_scale)
    motion = 
        LandoltMotion(; 
                    dimensions = S2V(Float64(config.arena), 
                                       Float64(config.arena)),
                    pos_sd = k * 1.0,
                    rect_long = k * RECT_LONG,
                    rect_short = k * RECT_SHORT,
                    thickness = k * RECT_THICK,
                    gap_small = k * GAP_DIFF,
                    gap_large = k * GAP_EASY,
                    d_pos = 0.25,
                    d_theta = 0.25,
                    d_gap_dir = 0.25,
                    d_gap_width = k * 0.1)
    
    graphics = RFGraphics((config.arena, config.arena), S2V32(0, 0), gt_states[1];
                          noise_scale = 1.00,
                          alpha=1.25,
                          ecc_scale_ratio = .05,
                          fovea_ratio = .05,
                            rf_floor_ratio   = 0.005,
                          packing = 1.5,
                          packing_growth = -0.001
                         )
    @show length(graphics.fields.fields)
    wm = WorldModel(motion, graphics)
    
    max_reach = maximum(maximum(abs.([o.pos[1], o.pos[2]]) for o in s.objects)
                        for s in gt_states)
end

# ╔═╡ 4e023fc2-bd04-47db-aafc-af79187bfdd5
md"""
Maximum |coordinate| over the loaded steps: $(round.(max_reach, digits = 1)) units
(arena half-extent $(config.arena ÷ 2)).
"""

# ╔═╡ 011c008c-6ef3-4efe-8227-f1578b35f1c8
md"""
## Agent modules

Identical to `fixation.jl`, with `ntarget` taken from the configuration
(the converter marks objects 1..3 as targets for this dataset).
"""

# ╔═╡ 6e57324b-e0fc-425f-9edf-9641c7c20abd
function init_model()

    init_positions = [obj.pos for obj = gt_states[1].objects]
    vis = PFPerception(
        PFProtocol(; particles = config.particles),
        (0, init_positions, wm),
        choicemap()
    )
    vstate = PFPerceptionState(vis, landolt_model)
    perception = MentalModule(vis, vstate)
    
    decision_making = MentalModule(WagnerSearch())
    
    attention = MentalModule(AdaptiveComputation(
        base_steps = 9,
        buffer_size = 1000,
        nns = 20,
        itemp = 0.5,
        load = 20,
        load_m = 10.0,
        load_x0 = -50.0,
        vis_partition = WMPartition{ACE.LTrace}(),
        cog_partition = WMPartition{ACE.PiTrace}(),
    ))
    
    arena = config.arena
    fixation = MentalModule(GDFixation(;
        # Gain threshold in nats of coverage log-density, not loss units: the
        # coverage term is now `-log p`, so a gain of 1E-3 corresponds to a
        # 0.1% increase in the relevance density under the fixation.
        eta_saccade = 1E-3,
        lr = 1.0,
        num_steps = 20,
        # Both in degrees, like the scene. The defaults (bounds ±400,
        # sigma_fovea 16) are pixel-scale in the bounds; `sigma_fovea` is the
        # kernel width of the coverage density and also the ascent step, so it
        # must exceed about a third of the object spacing for relevance to
        # transfer between objects (spacing ~35 deg here).
        bounds = (S2V(-arena / 2, -arena / 2), S2V(arena / 2, arena / 2)),
        sigma_fovea = 8.0,
        lambda_l2 = 0.01,
        lambda_smooth = 0.001,
    ))


    (perception, decision_making, attention, fixation)
end

# ╔═╡ c9f2a0b1-0f5f-4b7f-9d0e-6a1c9e0b7d31
md"""
## Run the model

The loop is unchanged: fixate, render the receptive-field observation at the
current fixation, and step perception → target designation → attention →
fixation. `gt_states[t]` here is a recorded frame rather than a sampled one.

The snapshot carries four panes: ground truth, the receptive-field observation,
the inferred world with attention markers, and the task-relevance field that the
fixation controller optimises. The same quantities are also logged per tick in
`fix_log` (see below) so that a failure to saccade can be read off a trace as
well as a frame.
"""

# ╔═╡ d81c4a55-7c83-4e2b-9a55-2f5f4c2b6e10
function run_trial(gt_states, wm)
    (perception, decision_making, attention, fixation) = init_model()
    time = length(gt_states)
    avg_runtime = zeros(4)
    snapshots = Vector{Drawing}(undef, time)
    # Columns: L(fix), L(prop), gain, |prop - fix|, avg_load
    fix_log = zeros(time, 5)

    for t in 1:time
        _, fstate = mparse(fixation)
        current_fix = S2V(fstate.fixation[1], fstate.fixation[2])

        ACE.sync_scene(wm.graphics, gt_states[t], current_fix)
        obs_sample = ACE.field_predict(wm.graphics)

        obs_t = choicemap(
            (:states => t => :observe, obs_sample),
            (:states => t => :fixation, current_fix)
        )

        stats = @timed ACE.step_module!(perception, t, obs_t)
        avg_runtime[1] += stats.time
        stats = @timed ACE.step_module!(decision_making, t, perception)
        avg_runtime[2] += stats.time
        stats = @timed ACE.step_module!(attention, t, perception, decision_making)
        avg_runtime[3] += stats.time
        stats = @timed ACE.step_module!(fixation, t, perception, attention)
        avg_runtime[4] += stats.time

        fprot, fstate = mparse(fixation)
        _, astate = mparse(attention)
        if !isempty(fstate.targets)
            fix_x = Float64(fstate.fixation[1])
            fix_y = Float64(fstate.fixation[2])
            pro_x = Float64(fstate.proposal[1])
            pro_y = Float64(fstate.proposal[2])
            # Coverage log-density (nats), the position-dependent term of the
            # controller's objective and the quantity the visualiser shades.
            # Higher is better; the visualiser reports its negation.
            sigma_f = Float64(fprot.sigma_fovea)
            fix_log[t, 1] = ACE.log_coverage_density(fstate.targets, fstate.weights,
                                                     sigma_f, fix_x, fix_y)
            fix_log[t, 2] = ACE.log_coverage_density(fstate.targets, fstate.weights,
                                                     sigma_f, pro_x, pro_y)
            fix_log[t, 3] = fstate.gain
            fix_log[t, 4] = hypot(pro_x - fix_x, pro_y - fix_y)
            fix_log[t, 5] = astate.avg_load
        end

        ppd = config.ppd
        arena = config.arena
        # One target box is a little larger than a stimulus (0.69 deg long at
        # k = 1), so it scales with the display like everything else.
        box_size = 1.2 * config.stim_scale

        inferred = paint_state(perception, false; ppd = ppd)
        inferred = paint_state(decision_making, inferred, false; box_size = box_size)
        inferred = paint_state(attention, inferred; canvas_dims = (arena, arena))
        relevance = paint_state(fixation, true; ppd = ppd, canvas_dims = (arena, arena))

        snapshots[t] = hcat(
            paint_state(gt_states[t], wm, true; ppd = ppd),
            paint_state(wm.graphics, gt_states[t];
                        fixation = current_fix,
                        show_objects = true, back_color = "black",
                        fill_gamma = 0.5,
                        fill_floor = 0.3,
                        ppd = ppd,
                       canvas_dims = (arena, arena)),
            relevance,
            inferred;
            hpad = 10
        )
    end

    per_step = avg_runtime ./ time .* 1000
    @printf "Average runtime: V %.2fms | D %.2fms | A %.2fms | F %.2fms\n" per_step...
    return (snapshots = snapshots, fix_log = fix_log)
end

# ╔═╡ e0b3d1c9-5f2a-4a4b-8c1d-3e7a9b6c5f42
begin
    result = run_trial(gt_states, wm);
    snapshots = result.snapshots;
    fix_log = result.fix_log;
end;

# ╔═╡ f2c9b7a3-1d4e-4f5a-8b6c-9d0e1f2a3b4c
@bind time_step Slider(1:length(snapshots), default = 1,
                       show_value = x -> @sprintf("  step %d / %d  (t = %.2f s)",
                                                  x, length(snapshots), (x - 1) / step_hz))

# ╔═╡ a7f3c2d1-4b5e-4f6a-9c8d-2e1f0a3b5c7d
snapshots[time_step]

# ╔═╡ b3e8f1a2-6c7d-4e5f-8a9b-1c2d3e4f5a6b
"""
    save_snapshots_as_mp4(snapshots, output_file="track_playback.mp4";
                          fps=6, temp_dir=mktempdir())

Exports each frame via Julia's `Base.show` MIME interface and compiles to MP4
with ffmpeg.
"""
function save_snapshots_as_mp4(snapshots, output_file = "track_playback.mp4";
                               fps = 6, temp_dir = mktempdir())
    @info "Exporting $(length(snapshots)) frames to $temp_dir..."

    sample = first(snapshots)
    use_png = showable(MIME("image/png"), sample)
    mime_type = use_png ? MIME("image/png") : MIME("image/svg+xml")
    ext = use_png ? "png" : "svg"

    for (i, d) in enumerate(snapshots)
        frame_path = joinpath(temp_dir, @sprintf("frame_%04d.%s", i, ext))
        open(frame_path, "w") do io
            show(io, mime_type, d)
        end
    end

    input_pattern = joinpath(temp_dir, "frame_%04d.$ext")
    @info "Compiling video with ffmpeg -> $output_file"
    run(`ffmpeg -y -framerate $fps -i $input_pattern -c:v libx264 -pix_fmt yuv420p -crf 18 $output_file`)

    @info "Animation saved to $output_file"
    return output_file
end

# ╔═╡ 4c8e2a17-6d3b-4f90-a2c5-8b7e1f0d9c36
# ╠═╡ disabled = true
#=╠═╡
save_snapshots_as_mp4(snapshots, "track_playback_$(config.traj).mp4")
  ╠═╡ =#

# ╔═╡ b4d8e6a2-7c31-4f9e-8a2d-1c5e0f3b9a62
md"""
### Fixation trace

`L(fix)` and `L(prop)` are the weighted foveal loss `sum_i w_i ||t_i - f|| /
sum_i w_i` in world units at the current fixation and at the fixation the
optimiser proposes; their difference is the gain that `eta_saccade` gates. Both
are the quantity the controller minimises, so they are coordinates in the same
unit as the contours of the fourth pane. A flat `L(fix)` with a falling
`L(prop)` means the optimiser wants to move but the gate is refusing. Two
consecutive large `L(prop)` values mean the fixation is far, in the weighted
sense, from every relevance support point: a relevance or perception problem
rather than a controller problem.
"""

# ╔═╡ a2f6c9d4-3e8b-4a17-b5c0-6d9f2e7b1c84
begin
    println("   t    t[s]   L(fix)   L(prop)     gain    |df|    load")
    for t in 1:size(fix_log, 1)
        @printf "%4d  %6.2f  %8.5f  %8.5f  %8.5f  %6.1f  %5.2f\n" t (t - 1) / step_hz fix_log[t, 1:5]...
    end
end

# ╔═╡ Cell order:
# ╟─ae4cb95e-9c2b-11f1-b71e-69c35553de00
# ╟─8b1f4e60-2a9d-4c73-b5e8-1f7a3c9d0e42
# ╟─2a00b05f-4baf-4af5-91fc-00b99a5ac370
# ╟─135afeb1-d2cf-457c-81eb-35affdeedb8a
# ╠═5e85800e-df74-4260-8699-fa1988e7e0b1
# ╟─cf3a05ac-1306-46ef-a4d8-c570b2a8b83b
# ╟─3c7d9a10-8b2e-4c5d-9f1a-6d0b8e2c4a73
# ╠═9e4a2b71-5c6f-4d38-a0b9-7f1c3e5d8b26
# ╠═5d0f462b-2555-434e-959a-b93b76d08ad4
# ╟─a39ed78b-8d8d-45d7-ac01-c8fb7a468926
# ╠═a3f563da-6435-4148-b76f-add056cd4074
# ╟─4e023fc2-bd04-47db-aafc-af79187bfdd5
# ╟─011c008c-6ef3-4efe-8227-f1578b35f1c8
# ╠═6e57324b-e0fc-425f-9edf-9641c7c20abd
# ╟─c9f2a0b1-0f5f-4b7f-9d0e-6a1c9e0b7d31
# ╠═d81c4a55-7c83-4e2b-9a55-2f5f4c2b6e10
# ╠═e0b3d1c9-5f2a-4a4b-8c1d-3e7a9b6c5f42
# ╟─f2c9b7a3-1d4e-4f5a-8b6c-9d0e1f2a3b4c
# ╟─a7f3c2d1-4b5e-4f6a-9c8d-2e1f0a3b5c7d
# ╟─b3e8f1a2-6c7d-4e5f-8a9b-1c2d3e4f5a6b
# ╠═4c8e2a17-6d3b-4f90-a2c5-8b7e1f0d9c36
# ╟─b4d8e6a2-7c31-4f9e-8a2d-1c5e0f3b9a62
# ╟─a2f6c9d4-3e8b-4a17-b5c0-6d9f2e7b1c84
