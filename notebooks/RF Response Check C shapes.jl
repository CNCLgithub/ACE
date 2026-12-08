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

# ╔═╡ a1000000-0000-4000-8000-000000000001
begin
    using Pkg
    Pkg.activate(joinpath(@__DIR__, ".."))

    using PlutoUI
    using Printf
    using Random
    using PlutoUI: Slider
    using GLMakie
    
    using Revise
    using ACE


    Random.seed!(7)
end

# ╔═╡ a1000000-0000-4000-8000-000000000002
md"""
# C-shape (Landolt C) field responses

Minimal `LandoltC` companion to `notebooks/RF Response Check.jl`: a small scene of
C shapes (axis-aligned rectangles with a gap) evaluated at a fixed fixation with
the same graphics model. No particle filter, no motion, no controller.

Two quantities are compared. The **prediction** is `means_buf` after
`predict_rf_stats!`; the **observation** is `field_predict`. With observation
noise disabled the two must be equal, so the largest difference is printed: any
non-zero value is a wiring error rather than a modelling choice.

The table reports, per field that sees part of a C, how many quadrature nodes
survive the field support test and the response energy `sqrt(mean |mu|^2)`. The
last cells draw the quadrature clouds and sweep one C shape over a grid so the
rectangle-with-gap geometry can be inspected directly.
"""

# ╔═╡ a1000000-0000-4000-8000-000000000003
begin
    # C shapes live in the same world units as the receptive-field arena below.
    # height = long edge, width = short edge, gap_width = notch width, theta =
    # rotation of the long axis counter-clockwise from vertical, gap_direction =
    # side the notch sits on in the object frame (0 left, pi/2 down, pi right,
    # 3pi/2 up). A notch in a long edge keeps the long axis vertical; a notch in
    # a short end needs the long axis horizontal, i.e. theta = pi/2. Use an
    # `Object[...]` literal so the `Vector{Object}` field of `WorldState` is
    # satisfied.
    scene = WorldState(Object[
        ACE.LandoltC(S2V(  0,   0), 0.0,      60, 20, 6, 0.0,       3),  # upright, gap left
        ACE.LandoltC(S2V( 80,  60), 0.0,      60, 20, 6, pi,        3),  # upright, gap right
        ACE.LandoltC(S2V(-80,  60), pi / 2,   60, 20, 6, pi,        3),  # on its side, gap up
        ACE.LandoltC(S2V( 80, -60), pi / 2,   60, 20, 6, 0.0,       3),  # on its side, gap down
        ACE.LandoltC(S2V(-80, -60), pi / 4,   60, 20, 6, 0.0,       3),  # rotated, gap down-left
    ])

    FIX = S2V32(0, 0)
    arena = 400

    graphics = RFGraphics((arena, arena), FIX, scene;
                          noise_scale = 5.00,
                          alpha = 1.5, ecc_scale_ratio = 0.05,
                          rf_floor_ratio = 0.01)
    n_fields = length(graphics.fields.fields)
    n_comp = ACE.n_atoms(graphics.fields)
    @show length(scene.objects) n_fields n_comp
end

# ╔═╡ a1000000-0000-4000-8000-000000000004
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

# ╔═╡ a1000000-0000-4000-8000-000000000005
begin
    function field_rows(pred, graphics, scene, fix)
        rows = NamedTuple[]
        for (i, rf) in enumerate(graphics.fields.fields)
            nodes = 0
            weight = 0.0
            for obj in scene.objects
                _, cloud, ws = ACE.graphics_state(obj, fix)
                for (p, w) in zip(cloud, ws)
                    dx = p[1] - Float64(rf.x)
                    dy = p[2] - Float64(rf.y)
                    if dx * dx + dy * dy < Float64(rf.r)^2
                        nodes += 1
                        weight += w
                    end
                end
            end
            nodes == 0 && continue
            energy = sqrt(sum(abs2, pred[:, i]) / size(pred, 1))
            push!(rows, (i = i,
                         ecc = hypot(Float64(rf.x), Float64(rf.y)),
                         r = Float64(rf.r),
                         nodes = nodes,
                         weight = weight,
                         energy = energy))
        end
        sort!(rows; by = row -> row.ecc)
    end

    rows = field_rows(pred, graphics, scene, FIX)

    io = IOBuffer()
    println(io, "field   ecc     r  nodes   weight  |mu|")
    for row in rows
        @printf(io, "%5d %5.1f %5.1f %5d %8.2f %6.3f\n",
                row.i, row.ecc, row.r, row.nodes, row.weight, row.energy)
    end
    println(io, "$(length(rows)) fields see part of a C")
    print(String(take!(io)))
end

# ╔═╡ a1000000-0000-4000-8000-000000000006
@bind pick Slider(1:max(length(rows), 1), default = 1, show_value = true)

# ╔═╡ a1000000-0000-4000-8000-000000000007
begin
    i = rows[pick].i
    
    _rf = graphics.fields.fields[i]
    atoms = graphics.fields.filters[i].wavelets

    _io = IOBuffer()
    @printf(_io, "field %d at (%.2f, %.2f), r = %.2f, %d nodes inside\n",
            i, _rf.x, _rf.y, _rf.r, rows[pick].nodes)
    println(_io, " comp     s     |k|     pred_re    pred_im     |pred|      |obs|  |obs-pred|")
    for j in eachindex(atoms)
        @printf(_io, "%5d %5.2f %7.3f %11.3f %10.3f %10.3f %10.3f %10.2e\n",
                j, atoms[j].s, hypot(atoms[j].k...),
                real(pred[j, i]), imag(pred[j, i]),
                abs(pred[j, i]), abs(obs[j, i]), abs(obs[j, i] - pred[j, i]))
    end
    print(String(take!(_io)))
end

# ╔═╡ a1000000-0000-4000-8000-000000000008
begin
    fig = Figure(size = (700, 700))
    _ax = Axis(fig[1, 1]; aspect = DataAspect(),
              title = "C-shape quadrature clouds (fixation-relative)")

    for (k, obj) in enumerate(scene.objects)
        _, cloud, _ = ACE.graphics_state(obj, FIX)
        scatter!(_ax, [p[1] for p in cloud], [p[2] for p in cloud];
                 markersize = 4, label = "C $k")
    end

    rf = graphics.fields.fields[rows[pick].i]
    t = range(0, 2pi; length = 101)
    lines!(_ax, Float64(rf.x) .+ Float64(rf.r) .* cos.(t),
               Float64(rf.y) .+ Float64(rf.r) .* sin.(t);
           color = :red, linewidth = 2, label = "field $(rows[pick].i)")
    scatter!(_ax, [0.0], [0.0]; color = :white, marker = :xcross, label = "fixation")
    axislegend(_ax; position = :lt)
    fig
end

# ╔═╡ a1000000-0000-4000-8000-000000000009
md"""
## Likelihood topography sweep

The observation, fixation, and all other C shapes are held fixed. One selected
C shape is moved over a square grid around its true position. At each grid point
the forward model is recomputed and the complete observation is scored with
`jet_logpdf`, exactly as in the perception likelihood.

The true position is marked in red and the grid maximum in cyan. A smooth
likelihood with a single basin puts those marks close together.
"""

# ╔═╡ a1000000-0000-4000-8000-00000000000a
@bind sweep_object Slider(1:length(scene.objects), default = 5, show_value = true)

# ╔═╡ a1000000-0000-4000-8000-00000000000b
begin
    target = scene.objects[sweep_object]::ACE.LandoltC
    target_pos = target.pos
    sweep_extent = max(20.0, target.height)
    sweep_n = 41  # odd, so the grid contains the true position exactly
    sweep_xs = collect(range(target_pos[1] - sweep_extent,
                             target_pos[1] + sweep_extent; length = sweep_n))
    sweep_ys = collect(range(target_pos[2] - sweep_extent,
                             target_pos[2] + sweep_extent; length = sweep_n))

    sweep_ll = Matrix{Float64}(undef, sweep_n, sweep_n)
    candidate_objects = copy(scene.objects)
    candidate_pred = Matrix{ComplexF64}(undef, n_comp, n_fields)

    for (ix, x) in enumerate(sweep_xs), (iy, y) in enumerate(sweep_ys)
        candidate_objects[sweep_object] =
            ACE.LandoltC(S2V(x, y), target.theta, target.height, target.width,
                         target.gap_width, target.gap_direction, target.thickness)
        ACE.predict_rf_stats!(candidate_pred, FIX, graphics.fields, candidate_objects)
        sweep_ll[ix, iy] = ACE.jet_logpdf(obs, candidate_pred, graphics.sigmas)
    end

    sweep_rel = sweep_ll .- maximum(sweep_ll)
    sweep_best = argmax(sweep_ll)
    sweep_best_pos = (sweep_xs[sweep_best[1]], sweep_ys[sweep_best[2]])
    sweep_center = div(sweep_n + 1, 2)
end

# ╔═╡ a1000000-0000-4000-8000-00000000000c
begin
    println("Likelihood topography for C object $sweep_object")
    @printf("Grid: %d x %d points, extent +/- %.2f\n", sweep_n, sweep_n, sweep_extent)
    @printf("True position: (%8.3f, %8.3f), log p = %.6f\n",
            target_pos[1], target_pos[2], sweep_ll[sweep_center, sweep_center])
    @printf("Grid maximum:  (%8.3f, %8.3f), log p = %.6f\n",
            sweep_best_pos[1], sweep_best_pos[2], maximum(sweep_ll))
    @printf("Peak offset from truth: %.3f; log p(true) - log p(max) = %.6f\n",
            hypot(sweep_best_pos[1] - target_pos[1],
                  sweep_best_pos[2] - target_pos[2]),
            sweep_ll[sweep_center, sweep_center] - maximum(sweep_ll))
end

# ╔═╡ a1000000-0000-4000-8000-00000000000d
begin
    fig2 = Figure(size = (1100, 440))
    __ax = Axis(fig2[1, 1];
              title = "Jet log-likelihood: C object $sweep_object",
              xlabel = "candidate x", ylabel = "candidate y",
              aspect = DataAspect())
    hm = heatmap!(__ax, sweep_xs, sweep_ys, sweep_rel; colormap = :viridis)
    contour!(__ax, sweep_xs, sweep_ys, sweep_rel;
             levels = 8, color = (:white, 0.45), linewidth = 1)
    scatter!(__ax, [target_pos[1]], [target_pos[2]];
             color = :red, marker = :xcross, markersize = 16, label = "true")
    scatter!(__ax, [sweep_best_pos[1]], [sweep_best_pos[2]];
             color = :cyan, marker = :circle, markersize = 10, label = "grid max")
    axislegend(__ax; position = :lb)
    Colorbar(fig2[1, 2], hm; label = "log p - grid maximum")

    ax2 = Axis(fig2[1, 3];
               title = "Cross-sections through true position",
               xlabel = "candidate coordinate", ylabel = "log p - grid maximum")
    lines!(ax2, sweep_xs, sweep_rel[:, sweep_center]; label = "vary x")
    lines!(ax2, sweep_ys, sweep_rel[sweep_center, :]; label = "vary y")
    axislegend(ax2; position = :lb)
    fig2
end

# ╔═╡ Cell order:
# ╠═a1000000-0000-4000-8000-000000000001
# ╟─a1000000-0000-4000-8000-000000000002
# ╠═a1000000-0000-4000-8000-000000000003
# ╠═a1000000-0000-4000-8000-000000000004
# ╠═a1000000-0000-4000-8000-000000000005
# ╟─a1000000-0000-4000-8000-000000000006
# ╟─a1000000-0000-4000-8000-000000000007
# ╟─a1000000-0000-4000-8000-000000000008
# ╟─a1000000-0000-4000-8000-000000000009
# ╠═a1000000-0000-4000-8000-00000000000a
# ╠═a1000000-0000-4000-8000-00000000000b
# ╟─a1000000-0000-4000-8000-00000000000c
# ╠═a1000000-0000-4000-8000-00000000000d
