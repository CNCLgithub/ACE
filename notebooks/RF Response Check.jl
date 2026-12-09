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

# ╔═╡ 6eef5083-2a48-4883-90a1-3aa14bb23b00
begin
    using Pkg
    Pkg.activate(joinpath(@__DIR__, ".."))

    using PlutoUI
    using Printf
    using Random
    using CodecZlib
    using DelimitedFiles

    using PlutoUI: Slider

    using Revise
    using ACE
    using GLMakie

    Random.seed!(7)
end

# ╔═╡ b929ac84-483b-489e-bfb7-34feed6070be
md"""
# Gabor component responses in fields that contain an object

Minimal companion to `mot_trial.jl`: the first frame of the same stimulus
trajectory (`config.traj`), the same graphics model built with the same
keywords, held at the initial fixation. No particle filter, no motion, no
controller.

Two quantities are compared per field. The **prediction** is `means_buf` after
`predict_rf_stats!`, the mean jet the generative model declares. The
**observation** is the matrix returned by `field_predict`, which is what the
particle filter is conditioned on. With observation noise disabled the two must
be equal, so the notebook prints the largest difference between them and any
other discrepancy is a wiring error rather than a modelling choice.

The table then reports, per field, how many quadrature nodes of the object
survive the field's support test, the analytic covered fraction
`A_intersection / (pi rho^2)`, and the response energy, `sqrt(mean |mu|^2)`.
In a forward model of the form described in `jet_logpdf` the response is
proportional to the covered fraction, so the ratio in the last column should be
flat across fields of different radius. Every departure from flatness is
either quadrature noise (the node count is 0..24 and the weights are object
area elements) or a scale that grows with the field radius.
"""

# ╔═╡ b9b97f63-f89d-4ec5-838f-9fa55800de6d
begin
    # Same configuration as `notebooks/mot_trial.jl`.
    config = (tracks_dir = abspath(@__DIR__, "..", "data", "mot", "ace"),
              traj = 2, arena = 400)

    # First frame of one trajectory, built as `load_ace_tracks` builds it.
    function first_frame(dir, traj)
        path = joinpath(dir, @sprintf("ace_traj_%03d.csv", traj))
        isfile(path) || (path = path * ".gz")
        bytes = endswith(path, ".gz") ?
                transcode(CodecZlib.GzipDecompressor, read(path)) : read(path)
        io = IOBuffer(bytes)
        header = strip.(split(readline(io), ','))
        col = Dict(name => i for (i, name) in enumerate(header))
        table = readdlm(io, ',', Float64)
        rows = table[Int.(table[:, col["frame"]]) .== minimum(table[:, col["frame"]]), :]
        rows = rows[sortperm(rows[:, col["object"]]), :]
        return WorldState([
            Disc(S2V(r[col["x"]], r[col["y"]]),
                 S2V(r[col["vx"]], r[col["vy"]]),
                 r[col["radius"]])
            for r in eachrow(rows)])
    end

    scene = first_frame(config.tracks_dir, config.traj)

    # Track coordinates are arena-centred, half-extent `arena / 2`, y downward.
    # Frame 1 is observed at the initial fixation of `GDFixationState()`, the
    # arena centre.
    # FIX = S2V32(0.0, 0.0)
    FIX = S2V32(78, 19)


    graphics = RFGraphics((config.arena, config.arena), FIX, scene;
                          noise_scale = 5.00,
                          alpha = 1.5, ecc_scale_ratio = 0.05,
                         rf_floor_ratio = 0.01)
    n_fields = length(graphics.fields.fields)
    n_comp = ACE.n_atoms(graphics.fields)
    @show length(scene.objects) n_fields n_comp
end

# ╔═╡ 71ece482-2732-4405-bac2-c3fdb7a6990d
begin
    # Prediction: the mean jet of the generative model.
    pred = Matrix{ComplexF64}(undef, n_comp, n_fields)
    ACE.predict_rf_stats!(pred, FIX, graphics.fields, scene.objects)

    # Observation: what the particle filter is conditioned on.
    ACE.sync_scene(graphics, scene, S2V(Float64(FIX[1]), Float64(FIX[2])))
    obs = ACE.field_predict(graphics)

    @show size(pred) size(obs)
    @show maximum(abs.(obs - pred))
end

# ╔═╡ 401f4aba-2757-459d-a077-cc9287fcccf1
begin
    # Fields that see any object: nodes surviving the support test, analytic
    # covered fraction, response energy.
    function field_rows(pred, graphics, scene, fix)
        rows = NamedTuple[]
        for (i, rf) in enumerate(graphics.fields.fields)
            nodes = 0
            covered = 0.0
            for obj in scene.objects
                _, cloud, _ = ACE.graphics_state(obj, fix)
                for p in cloud
                    dx = p[1] - Float64(rf.x)
                    dy = p[2] - Float64(rf.y)
                    dx * dx + dy * dy < Float64(rf.r)^2 && (nodes += 1)
                end
                covered += Float64(ACE.circle_circle_intersection(
                    rf.x, rf.y, rf.r,
                    Float32(obj.pos[1] - fix[1]),
                    Float32(obj.pos[2] - fix[2]),
                    Float32(obj.radius)))
            end
            (nodes == 0 || covered == 0.0) && continue
            energy = sqrt(sum(abs2, pred[:, i]) / size(pred, 1))
            push!(rows, (i = i,
                         ecc = hypot(Float64(rf.x), Float64(rf.y)),
                         r = Float64(rf.r),
                         nodes = nodes,
                         cover = covered / (pi * Float64(rf.r)^2),
                         energy = energy))
        end
        sort!(rows; by = row -> row.ecc)
    end

    rows = field_rows(pred, graphics, scene, FIX)

    io = IOBuffer()
    println(io, "field   ecc     r  nodes   cover   |mu|   |mu|/cover")
    for row in rows
        @printf(io, "%5d %5.1f %5.1f %5d %7.3f %7.2f %11.2f\n",
                row.i, row.ecc, row.r, row.nodes, row.cover, row.energy,
                row.energy / row.cover)
    end
    println(io, "$(length(rows)) fields see an object")
    print(String(take!(io)))
end

# ╔═╡ 11fa52bd-01c9-4e2a-adaa-58b6f73c850b
@bind pick Slider(1:max(length(rows), 1), default = 1, show_value = true)

# ╔═╡ 99743639-8fab-48fa-a2ce-28a2f640dd8f
begin
    i = rows[pick].i
    rf = graphics.fields.fields[i]
    atoms = graphics.fields.filters[i].wavelets

    _io = IOBuffer()
    @printf(_io, "field %d at (%.2f, %.2f), r = %.2f, %d of %d nodes inside\n",
            i, rf.x, rf.y, rf.r, rows[pick].nodes, 6 * length(scene.objects))
    println(_io, " comp     s     |k|     pred_re    pred_im     |pred|      |obs|  |obs-pred|")
    for j in eachindex(atoms)
        @printf(_io, "%5d %5.2f %7.3f %11.3f %10.3f %10.3f %10.3f %10.2e\n",
                j, atoms[j].s, hypot(atoms[j].k...),
                real(pred[j, i]), imag(pred[j, i]),
                abs(pred[j, i]), abs(obs[j, i]), abs(obs[j, i] - pred[j, i]))
    end
    print(String(take!(_io)))
end

# ╔═╡ 3c0b4c7e-6d1f-4a90-9f5e-4a62a5f2b101
md"""
## Likelihood topography sweep

The observation `obs`, fixation, object shape, and all other objects are held
fixed. One selected disc is moved over a square grid centered on its true
position. At each grid point the forward model is recomputed and the complete
observation is scored with `jet_logpdf`, exactly as in the perception likelihood.

The heatmap shows log-likelihood relative to the grid maximum. The true position
is marked in red and the grid maximum in cyan. A smooth likelihood with a single
basin should place those marks close together; jagged cross-sections, isolated
peaks, or a maximum far from the truth localize the problem in the graphics
model rather than in the particle filter.
"""

# ╔═╡ 3c0b4c7e-6d1f-4a90-9f5e-4a62a5f2b102
@bind sweep_object Slider(1:length(scene.objects), default = 4, show_value = true)

# ╔═╡ 3c0b4c7e-6d1f-4a90-9f5e-4a62a5f2b103
begin
    target = scene.objects[sweep_object]
    target_pos = target.pos
    sweep_extent = max(20.0, 4 * target.radius)
    sweep_n = 41 # Odd, so the grid contains the true position exactly.
    sweep_xs = collect(range(target_pos[1] - sweep_extent,
                             target_pos[1] + sweep_extent; length = sweep_n))
    sweep_ys = collect(range(target_pos[2] - sweep_extent,
                             target_pos[2] + sweep_extent; length = sweep_n))

    sweep_ll = Matrix{Float64}(undef, sweep_n, sweep_n)
    candidate_objects = copy(scene.objects)
    candidate_pred = Matrix{ComplexF64}(undef, n_comp, n_fields)

    for (ix, x) in enumerate(sweep_xs), (iy, y) in enumerate(sweep_ys)
        candidate_objects[sweep_object] = Disc(S2V(x, y), target.vel, target.radius)
        ACE.predict_rf_stats!(candidate_pred, FIX, graphics.fields, candidate_objects)
        sweep_ll[ix, iy] = ACE.jet_logpdf(obs, candidate_pred, graphics.sigmas)
    end

    sweep_rel = sweep_ll .- maximum(sweep_ll)
    sweep_best = argmax(sweep_ll)
    sweep_best_pos = (sweep_xs[sweep_best[1]], sweep_ys[sweep_best[2]])
    sweep_center = (sweep_n + 1) ÷ 2
end

# ╔═╡ 3c0b4c7e-6d1f-4a90-9f5e-4a62a5f2b104
begin
    println("Likelihood topography for object $sweep_object")
    @printf("Grid: %d x %d points, extent +/- %.2f world units\n",
            sweep_n, sweep_n, sweep_extent)
    @printf("True position: (%8.3f, %8.3f), log p = %.6f\n",
            target_pos[1], target_pos[2],
            sweep_ll[sweep_center, sweep_center])
    @printf("Grid maximum:  (%8.3f, %8.3f), log p = %.6f\n",
            sweep_best_pos[1], sweep_best_pos[2], maximum(sweep_ll))
    @printf("Peak offset from truth: %.3f world units; log p(true) - log p(max) = %.6f\n",
            hypot(sweep_best_pos[1] - target_pos[1],
                  sweep_best_pos[2] - target_pos[2]),
            sweep_ll[sweep_center, sweep_center] - maximum(sweep_ll))
end

# ╔═╡ 3c0b4c7e-6d1f-4a90-9f5e-4a62a5f2b105
begin
    fig = Figure(size = (1100, 440))
    ax = Axis(fig[1, 1];
              title = "Jet log-likelihood: object $sweep_object",
              xlabel = "candidate x", ylabel = "candidate y",
              aspect = DataAspect())
    hm = heatmap!(ax, sweep_xs, sweep_ys, sweep_rel; colormap = :viridis)
    contour!(ax, sweep_xs, sweep_ys, sweep_rel;
             levels = 8, color = (:white, 0.45), linewidth = 1)
    scatter!(ax, [target_pos[1]], [target_pos[2]];
             color = :red, marker = :xcross, markersize = 16, label = "true")
    scatter!(ax, [sweep_best_pos[1]], [sweep_best_pos[2]];
             color = :cyan, marker = :circle, markersize = 10, label = "grid max")
    axislegend(ax; position = :lb)
    Colorbar(fig[1, 2], hm; label = "log p - grid maximum")

    ax2 = Axis(fig[1, 3];
               title = "Cross-sections through true position",
               xlabel = "candidate coordinate", ylabel = "log p - grid maximum")
    lines!(ax2, sweep_xs, sweep_rel[:, sweep_center]; label = "vary x")
    lines!(ax2, sweep_ys, sweep_rel[sweep_center, :]; label = "vary y")
    axislegend(ax2; position = :lb)
    fig
end

# ╔═╡ Cell order:
# ╠═6eef5083-2a48-4883-90a1-3aa14bb23b00
# ╟─b929ac84-483b-489e-bfb7-34feed6070be
# ╠═b9b97f63-f89d-4ec5-838f-9fa55800de6d
# ╟─71ece482-2732-4405-bac2-c3fdb7a6990d
# ╟─401f4aba-2757-459d-a077-cc9287fcccf1
# ╟─11fa52bd-01c9-4e2a-adaa-58b6f73c850b
# ╟─99743639-8fab-48fa-a2ce-28a2f640dd8f
# ╟─3c0b4c7e-6d1f-4a90-9f5e-4a62a5f2b101
# ╠═3c0b4c7e-6d1f-4a90-9f5e-4a62a5f2b102
# ╠═3c0b4c7e-6d1f-4a90-9f5e-4a62a5f2b103
# ╟─3c0b4c7e-6d1f-4a90-9f5e-4a62a5f2b104
# ╟─3c0b4c7e-6d1f-4a90-9f5e-4a62a5f2b105
