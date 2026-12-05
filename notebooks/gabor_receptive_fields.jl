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

# ╔═╡ 11111111-0000-0000-0000-000000000002
begin
    using Pkg
    # Point this at the ACE project (the directory holding ACE's Project.toml),
    # not at this script's parent: the project must resolve Gen, GenRFS and ACE.
    Pkg.activate(joinpath(@__DIR__, ".."))
    
    using GLMakie
    using StaticArrays
    using LinearAlgebra
    using Statistics
    using Printf
    using PlutoUI
end

# ╔═╡ 2220c88e-128e-4c83-b4ec-51e848b26aeb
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

# ╔═╡ 11111111-0000-0000-0000-000000000001
md"""
# Gabor jet forward model

Design notebook for the forward rendering function over Gabor jets.

The model is the one agreed in chat: an object is a physical state (pose) plus a
point cloud with appearance weights; a jet component is the weighted sum of one
Gabor atom evaluated at the posed points.

$$\mu_j(s) = |\det J_s| \sum_{p} a_p \, \psi_j(J_s x_p + t_s)$$

Sections:

1. Setup
2. Gabor bank design
3. Point-cloud quadrature
4. Forward model
5. Component responses for common objects
6. Likelihood and noise scale
7. Image encoding check

Dependencies are restricted to packages already in ACE's `Project.toml`.
`ACE` itself is not loaded; the structs below are stand-ins for its types.
"""

# ╔═╡ 11111111-0000-0000-0000-000000000003
md"""
## 1. Conventions

All angles in this notebook are radians unless a name ends in `_deg`.
All lengths are in degrees of visual angle. A pose is a pair `(J, t)`: a 2x2
linear map `J` and a translation `t`, both acting on object-frame points.
The determinant of `J` converts object-frame area to image-frame area, which is
why it multiplies the whole sum rather than each point.
"""

# ╔═╡ 22222222-0000-0000-0000-000000000001
md"""
## 2. Gabor bank design

An `Atom` is one Gabor receptive field: a Gaussian envelope of scale `σ` centred
at `c`, with a sinusoidal carrier of wavevector `k`. The carrier magnitude is
set through the ratio `λ/σ`, which is the only choice that matters for the
shape; `λ/σ = 2.5` gives roughly 1.5 visible cycles inside the envelope.
"""

# ╔═╡ 22222222-0000-0000-0000-000000000002
"""
    Atom

One Gabor receptive field.

# Fields
- `c`: envelope centre in image coordinates, in degrees.
- `σ`: envelope standard deviation, in degrees.
- `k`: carrier wavevector in radians per degree.
"""
struct Atom
    c::SVector{2,Float64}
    σ::Float64
    k::SVector{2,Float64}
end

# ╔═╡ 22222222-0000-0000-0000-000000000003
"""
    carrier(σ, θ; λ_over_σ = 2.5)

Carrier wavevector for an envelope of scale `σ` at orientation `θ`.

Magnitude is `2π/(λ_over_σ * σ)` and direction is `θ`, measured
counter-clockwise from the positive x axis.
"""
function carrier(σ::Float64, θ::Float64; λ_over_σ::Float64 = 2.5)
    λ = λ_over_σ * σ
    κ = 2π / λ
    return SVector(κ * cos(θ), κ * sin(θ))
end

# ╔═╡ 6c9c9db1-0675-469e-a042-46781e741153
"""
    gabor(a, y)

Evaluate atom `a` at image point `y`.

Returns `exp(-|y-c|²/2σ²) * exp(i k·(y-c))`, a complex number. The real part is
the even-symmetric filter (cosine carrier), the imaginary part the
odd-symmetric one (sine carrier).
"""
function gabor(a::Atom, y::SVector{2,Float64})
    d = y - a.c
    env = exp(-dot(d, d) / (2 * a.σ^2))
    ph = dot(a.k, d)
    return env * cis(ph)
end

# ╔═╡ 2eb8b752-8045-48df-81b3-245b917eea03
gabor(a::Atom, y::AbstractVector{<:Real}) = gabor(a, SVector{2,Float64}(y[1], y[2]))

# ╔═╡ 22222222-0000-0000-0000-000000000005
"""
    jet_bank(scales, θs; λ_over_σ = 2.5)

Bank of atoms all centred on the origin, one per (scale, orientation) pair.

This is the bank a jet is defined against: its length is the number of
components. Order is scale-major, then orientation.
"""
function jet_bank(scales::AbstractVector{<:Real}, θs::AbstractVector{<:Real};
                  λ_over_σ::Float64 = 2.5)
    atoms = Atom[]
    for σ in scales
        for θ in θs
            push!(atoms, Atom(SVector(0.0, 0.0), Float64(σ), carrier(Float64(σ), θ; λ_over_σ = λ_over_σ)))
        end
    end
    return atoms
end

# ╔═╡ 22222222-0000-0000-0000-000000000006
"""
    spatial_bank(scales, θs, extent, n; λ_over_σ = 2.5)

Bank with every (scale, orientation) repeated at each node of an `n x n` grid of
centres spanning `[-extent, extent]²`.

Used to draw activity maps of a whole scene. Length is
`n * n * length(scales) * length(θs)`.
"""
function spatial_bank(scales::AbstractVector{<:Real}, θs::AbstractVector{<:Real},
                      extent::Float64, n::Int; λ_over_σ::Float64 = 2.5)
    xs = range(-extent, extent, length = n)
    atoms = Atom[]
    for σ in scales, θ in θs, y in xs, x in xs
        push!(atoms, Atom(SVector(Float64(x), Float64(y)), Float64(σ),
                          carrier(Float64(σ), θ; λ_over_σ = λ_over_σ)))
    end
    return atoms
end

# ╔═╡ 22222222-0000-0000-0000-000000000007
md"""
### 2.1 Bank parameters

Adjust and re-run; every later cell follows the sliders.
"""

# ╔═╡ 22222222-0000-0000-0000-000000000008
@bind σ_small PlutoUI.Slider(0.2:0.05:1.5, default = 0.6, show_value = true)

# ╔═╡ 22222222-0000-0000-0000-000000000009
@bind σ_large PlutoUI.Slider(0.3:0.05:2.0, default = 1.2, show_value = true)

# ╔═╡ 22222222-0000-0000-0000-00000000000a
@bind n_orientations PlutoUI.Slider(2:1:8, default = 4, show_value = true)

# ╔═╡ 22222222-0000-0000-0000-00000000000b
@bind lambda_ratio PlutoUI.Slider(1.5:0.1:5.0, default = 2.5, show_value = true)

# ╔═╡ 22222222-0000-0000-0000-00000000000c
@bind map_extent PlutoUI.Slider(1.0:0.25:6.0, default = 2.0, show_value = true)

# ╔═╡ 22222222-0000-0000-0000-00000000000d
@bind map_n PlutoUI.Slider(5:2:31, default = 17, show_value = true)

# ╔═╡ 22222222-0000-0000-0000-00000000000e
begin
    scales = [σ_small, σ_large]
    θs = [π * (i - 1) / n_orientations for i in 1:n_orientations]
    atoms = jet_bank(scales, θs; λ_over_σ = lambda_ratio)
    n_components = length(atoms)
    @printf("components per jet: %d  (%d scales x %d orientations)\n",
            n_components, length(scales), length(θs))
end

# ╔═╡ 22222222-0000-0000-0000-00000000000f
begin
    component_labels = [@sprintf("s%.2f θ%03d", a.σ, round(Int, rad2deg(atan(a.k[2], a.k[1])) % 180))
                        for a in atoms]
    component_labels
end

# ╔═╡ 22222222-0000-0000-0000-000000000010
md"""
### 2.2 The atoms themselves

Each panel is the even part of one atom (cosine carrier) over a window of
`5σ`. Row is scale, column is orientation.
"""

# ╔═╡ 22222222-0000-0000-0000-000000000011
let
    fig = Figure(size = (170 * n_orientations, 170 * length(scales) + 60))
    for (i, σ) in enumerate(scales), (j, θ) in enumerate(θs)
        a = Atom(SVector(0.0, 0.0), σ, carrier(σ, θ; λ_over_σ = lambda_ratio))
        L = 3.0 * σ
        g = range(-L, L, length = 101)
        Z = [real(gabor(a, SVector(x, y))) for y in g, x in g]
        ax = Axis(fig[i, j]; aspect = DataAspect(), title = component_labels[(i - 1) * n_orientations + j],
                  titlesize = 9, xticklabelsvisible = false, yticklabelsvisible = false)
        heatmap!(ax, collect(g), collect(g), Z; colormap = :balance, colorrange = (-1, 1))
        hlines!(ax, 0.0; color = (:black, 0.15), linewidth = 0.5)
        vlines!(ax, 0.0; color = (:black, 0.15), linewidth = 0.5)
    end
    fig
end

# ╔═╡ 33333333-0000-0000-0000-000000000001
md"""
## 3. Point-cloud quadrature

A cloud is a vector of positions in the object frame plus a vector of weights.
Each weight is the object-frame area represented by that point times its
brightness, so `sum(weights)` is the total radiant mass of the object. Once the
cloud exists the model never sees the shape again: only `(x_p, a_p)` enters the
jet. All constructors below therefore return equal weights that sum to the area.
"""

# ╔═╡ 33333333-0000-0000-0000-000000000002
"""
    disc_cloud(R, n_r, n_a)

Uniform quadrature of a disc of radius `R` with `n_r` radial and `n_a` angular
points, `n_r * n_a` in total.

Points sit at the centre of equal-area annuli, so the rule is exact for
constants. Weights sum to `π R²`.
"""
function disc_cloud(R::Float64, n_r::Int, n_a::Int)
    pts = SVector{2,Float64}[]
    w = Float64[]
    A = π * R^2
    for i in 1:n_r
        r = R * sqrt((i - 0.5) / n_r)
        for j in 1:n_a
            θ = 2π * (j - 1) / n_a + (i - 1) * π / n_a
            push!(pts, SVector(r * cos(θ), r * sin(θ)))
            push!(w, A / (n_r * n_a))
        end
    end
    return pts, w
end

# ╔═╡ 33333333-0000-0000-0000-000000000003
"""
    point_disc_cloud(R)

One point for a disc: the centre of mass, weight `π R²`.

The crudest possible quadrature. Adequate while `R < σ`; its error is measured
in section 5.
"""
point_disc_cloud(R::Float64) = ([SVector(0.0, 0.0)], [π * R^2])

# ╔═╡ 33333333-0000-0000-0000-000000000004
"""
    ellipse_cloud(a, b, n_r, n_a)

Uniform quadrature of an ellipse with semi-axes `a` (x) and `b` (y).

The disc rule is applied in the unit disc and then scaled anisotropically;
weights sum to `π a b`.
"""
function ellipse_cloud(a::Float64, b::Float64, n_r::Int, n_a::Int)
    pts, w = disc_cloud(1.0, n_r, n_a)
    pts = [SVector(a * p[1], b * p[2]) for p in pts]
    return pts, w .* (a * b)
end

# ╔═╡ 33333333-0000-0000-0000-000000000005
"""
    arc_cloud(R, span, n; thickness = 0.15, centre = π/2)

Quadrature of a stroked circular arc (the letter C) of radius `R` spanning
`span` radians, with `n` points along the stroke centreline.

Weights are equal and sum to the stroke area `thickness * R * span`; the stroke
width itself is not resolved, being below the finest envelope in every
configuration used here.
"""
function arc_cloud(R::Float64, span::Float64, n::Int;
                  thickness::Float64 = 0.15, centre::Float64 = π / 2)
    A = thickness * R * span
    θ0 = centre - span / 2
    pts = [SVector(R * cos(θ0 + (i - 0.5) * span / n), R * sin(θ0 + (i - 0.5) * span / n))
           for i in 1:n]
    return pts, fill(A / n, n)
end

# ╔═╡ 33333333-0000-0000-0000-000000000006
md"""
### 3.1 Pose

`pose(J, t)` maps object-frame points into image coordinates. The determinant is
returned separately because it carries the area change; leave it out of `J` if
you would rather write the area factor by hand.
"""

# ╔═╡ 3f22f2c0-bea5-44a1-bee5-d0ababc65d7e
begin
    
    """
    Pose
    
    Object-to-image affine map: `x ↦ J x + t`.
    
    # Fields
    - `J`: 2x2 linear part, includes rotation, scale and shear.
    - `t`: translation of the object origin.
    """
    struct Pose
        J::SMatrix{2,2,Float64,4}
        t::SVector{2,Float64}
    end
    
    Pose(; rotation::Float64 = 0.0, scale::Float64 = 1.0, t = SVector(0.0, 0.0)) =
        Pose(SMatrix{2,2}(scale * cos(rotation), -scale * sin(rotation),
                          scale * sin(rotation),  scale * cos(rotation)), SVector{2,Float64}(t))

    (p::Pose)(x::SVector{2,Float64}) = p.J * x + p.t
end

# ╔═╡ 22e4bfae-7838-4e81-900a-0d552ebaff45
begin
    import LinearAlgebra: det
    det(p::Pose) = det(p.J)
end

# ╔═╡ 44444444-0000-0000-0000-000000000001
md"""
## 4. Forward model

Two functions. `jet` evaluates one object; `response_matrix` exposes the same
linear map as a matrix when the matrix itself is wanted (fitting appearance
weights, or building a covariance).
"""

# ╔═╡ 44444444-0000-0000-0000-000000000002
"""
    jet(atoms, cloud, weights, pose)

Predicted jet: one complex response per atom, in the order of `atoms`.

# Arguments
- `atoms`: filter bank, one `Atom` per component.
- `cloud`: point positions in the object frame.
- `weights`: appearance weight per point, same length as `cloud`.
- `pose`: object-to-image map; its determinant supplies the area factor.

# Returns
`Vector{ComplexF64}` of length `length(atoms)`.

Computes `|det J| * Σ_p a_p ψ_j(J x_p + t)`.
"""
function jet(atoms::Vector{Atom}, cloud::Vector{SVector{2,Float64}},
             weights::Vector{Float64}, pose::Pose)
    y = [pose(x) for x in cloud]
    μ = zeros(ComplexF64, length(atoms))
    for j in eachindex(atoms)
        acc = zero(ComplexF64)
        for p in eachindex(y)
            acc += weights[p] * gabor(atoms[j], y[p])
        end
        μ[j] = acc
    end
    return abs(det(pose)) .* μ
end

# ╔═╡ 44444444-0000-0000-0000-000000000003
"""
    response_matrix(atoms, cloud, weights, pose)

Matrix `G` of size `length(atoms) x length(cloud)` with
`G[j, p] = a_p ψ_j(J x_p + t)`, so that `jet(...) ≈ |det J| * G * ones(P)`.

Use when the linear operator is needed, not to compute a jet: `jet` is cheaper.
"""
function response_matrix(atoms::Vector{Atom}, cloud::Vector{SVector{2,Float64}},
                         weights::Vector{Float64}, pose::Pose)
    y = [pose(x) for x in cloud]
    G = zeros(ComplexF64, length(atoms), length(cloud))
    for j in eachindex(atoms), p in eachindex(y)
        G[j, p] = weights[p] * gabor(atoms[j], y[p])
    end
    return G
end

# ╔═╡ 44444444-0000-0000-0000-000000000004
md"""
### 4.1 Example objects

Same area throughout (a disc of radius 0.5°), so differences between panels are
shape and eccentricity alone, not size.
"""

# ╔═╡ 44444444-0000-0000-0000-000000000005
begin
    R0 = 0.5
    examples = Dict{String,Tuple{Vector{SVector{2,Float64}},Vector{Float64}}}()
    examples["disc, 1 pt"]        = point_disc_cloud(R0)
    examples["disc, 5 pts"]       = disc_cloud(R0, 2, 3)
    examples["disc, 20 pts"]      = disc_cloud(R0, 4, 5)
    examples["ellipse e=0.7"]     = ellipse_cloud(R0 / sqrt(1 - 0.7^2), R0 * sqrt(1 - 0.7^2), 4, 5)
    examples["C, 140° arc"]       = arc_cloud(1.1, deg2rad(140.0), 8)
    examples["C, 60° arc"]        = arc_cloud(1.1, deg2rad(60.0), 9)
    for (k, (pts, w)) in examples
        @printf("%-16s  %2d pts   area %.3f\n", k, length(pts), sum(w))
    end
end

# ╔═╡ 55555555-0000-0000-0000-000000000001
md"""
## 5. Component responses for common objects

Each row is one object, centred at the origin under the identity pose. Bars are
the jet components in the order of `atoms`: blue is the real part, orange the
imaginary part. This is the panel-H view, now driven by the sliders above.
"""

# ╔═╡ 55555555-0000-0000-0000-000000000002
identity_pose = Pose()

# ╔═╡ 55555555-0000-0000-0000-000000000003
begin
    names = sort(collect(keys(examples)))
    jets = Dict(n => jet(atoms, examples[n][1], examples[n][2], identity_pose) for n in names)
    names
end

# ╔═╡ 55555555-0000-0000-0000-000000000004
let
    fig = Figure(size = (620, 150 * length(names) + 60))
    axes = Axis[]
    for (i, n) in enumerate(names)
        ax = Axis(fig[i, 1]; title = n, titlesize = 10,
                  ylabel = i == cld(length(names), 2) ? "response" : "",
                  xticks = (1:n_components, component_labels), xticklabelsize = 7)
        push!(axes, ax)
        μ = jets[n]
        barplot!(ax, (1:n_components) .- 0.18, real.(μ); width = 0.34, color = :steelblue, label = "Re")
        barplot!(ax, (1:n_components) .+ 0.18, imag.(μ); width = 0.34, color = :darkorange, label = "Im")
        hlines!(ax, 0.0; color = :black, linewidth = 0.6)
        if i < length(names)
            hidexdecorations!(ax; grid = false)
        end
    end
    Legend(fig[0, 1], axes[1]; unique = true, orientation = :horizontal)
    rowgap!(fig.layout, 6)
    fig
end

# ╔═╡ 55555555-0000-0000-0000-000000000005
md"""
### 5.1 Signed detail

Signed values hide which components are large in magnitude. The table prints
moduli, which is what a downstream likelihood cares about through
`|x_j - μ_j|`.
"""

# ╔═╡ 55555555-0000-0000-0000-000000000006
let
    hdr = vcat(["object"], component_labels)
    rows = [vcat([n], [@sprintf("%.3f", abs(jets[n][j])) for j in 1:n_components]) for n in names]
    Markdown.parse("| " * join(hdr, " | ") * " |\n|" * repeat(" --- |", length(hdr)) * "\n" *
                   join(["| " * join(r, " | ") * " |" for r in rows], "\n"))
end

# ╔═╡ 55555555-0000-0000-0000-000000000007
md"""
### 5.2 Pose dependence

Rotating the object by `rotation` should permute the components when the
orientations divide 180° evenly; translating it should move activity between
components without changing the pooled energy much. Both are checks on the bank
rather than on the quadrature.
"""

# ╔═╡ 55555555-0000-0000-0000-000000000008
@bind test_rotation PlutoUI.Slider(0.0:π/12:2π, default = 0.0, show_value = true)

# ╔═╡ 55555555-0000-0000-0000-000000000009
@bind test_translation PlutoUI.Slider(-2.0:0.1:2.0, default = 0.0, show_value = true)

# ╔═╡ 55555555-0000-0000-0000-00000000000a
let
    p = Pose(; rotation = test_rotation, t = SVector(test_translation, 0.0))
    fig = Figure(size = (620, 420))
    ax = Axis(fig[1, 1]; title = "C, 140° arc, rotated and translated", titlesize = 10,
              xticks = (1:n_components, component_labels), xticklabelsize = 7)
    μ = jet(atoms, examples["C, 140° arc"][1], examples["C, 140° arc"][2], p)
    barplot!(ax, (1:n_components) .- 0.18, real.(μ); width = 0.34, color = :steelblue, label = "Re")
    barplot!(ax, (1:n_components) .+ 0.18, imag.(μ); width = 0.34, color = :darkorange, label = "Im")
    hlines!(ax, 0.0; color = :black, linewidth = 0.6)
    axislegend(ax; position = :rt)
    ax2 = Axis(fig[2, 1]; title = "pooled energy Σ|μ_j|² (invariant check)", titlesize = 10)
    energies = [sum(abs2, jet(atoms, examples[n][1], examples[n][2], p)) for n in names]
    barplot!(ax2, 1:length(names), energies; color = :gray50)
    ax2.xticks = (1:length(names), names)
    ax2.xticklabelsize = 7
    rowgap!(fig.layout, 10)
    fig
end

# ╔═╡ 55555555-0000-0000-0000-00000000000b
md"""
### 5.3 Activity map

The same forward model on the spatial bank: one atom per grid position, summed
over scales and orientations into a single energy map. `|det J|` is constant
across the map and omitted; it does not change the pattern.
"""

# ╔═╡ 55555555-0000-0000-0000-00000000000c
@bind map_object Select(collect(keys(examples)), default = "C, 140° arc")

# ╔═╡ 55555555-0000-0000-0000-00000000000d
let
    bank = spatial_bank(scales, θs, map_extent, map_n; λ_over_σ = lambda_ratio)
    pts, w = examples[map_object]
    μ = jet(bank, pts, w, identity_pose)
    n_scale = length(scales)
    n_or = length(θs)
    # layout of spatial_bank: for σ, θ, y, x
    E = [sum(abs2, μ[((i - 1) * n_or + (j - 1)) * map_n^2 + (iy - 1) * map_n + ix])
         for i in 1:n_scale, j in 1:n_or, iy in 1:map_n, ix in 1:map_n]
    xs = range(-map_extent, map_extent, length = map_n)
    fig = Figure(size = (760, 420))
    for i in 1:n_scale
        ax = Axis(fig[1, i]; aspect = DataAspect(), title = @sprintf("σ = %.2f", scales[i]), titlesize = 10)
        heatmap!(ax, collect(xs), collect(xs), dropdims(sum(E[i, :, :, :]; dims = 1); dims = 1); colormap = :magma)
        scatter!(ax, [p[1] for p in pts], [p[2] for p in pts]; color = :cyan, markersize = 6)
    end
    fig[0, :] = Label(fig, map_object, fontsize = 12)
    fig
end

# ╔═╡ 66666666-0000-0000-0000-000000000001
md"""
## 6. Likelihood and noise scale

The observation model is

$$x \mid s \;\sim\; \mathcal{N}_{\mathbb{C}}\bigl(\mu(s),\ \operatorname{diag}(\sigma_j^2)\bigr)$$

with `μ(s)` from `jet` and `σ_j` a modelling choice. Components are
independent, and within a component the real and imaginary parts are
independent with equal variance. Written over the `2N` real coordinates
`(Re x_1, Im x_1, …, Re x_N, Im x_N)`:

$$\log p(x \mid \mu, \sigma) = -\sum_j \Bigl[\log(2\pi\sigma_j^2) + \frac{|x_j - \mu_j|^2}{2\sigma_j^2}\Bigr]$$

Two properties follow and both matter for design:

- with a scalar `σ`, inference over `s` reduces to minimising `Σ|x_j - μ_j|²`,
  i.e. nearest neighbour search in jet space;
- any `σ_j` that is not a function of the atom's own attributes `(σ_env, θ)`
  breaks the equivariance that section 5.2 checks.
"""

# ╔═╡ 66666666-0000-0000-0000-000000000002
"""
    loglik_jet(x, μ, σ)

Log-density of an observed jet `x` under independent complex Gaussian noise.

# Arguments
- `x`: observed jet, length N, complex.
- `μ`: predicted mean from `jet`, same length and atom order.
- `σ`: standard deviation per component; a scalar applies to all components,
  a vector gives one scale per component.

Density is with respect to `(Re x_1, Im x_1, …, Re x_N, Im x_N)`; the
`2πσ²` per component carries the Jacobian from two reals to one complex number.
"""
function loglik_jet(x::AbstractVector{ComplexF64}, μ::AbstractVector{ComplexF64},
                    σ::Union{Real,AbstractVector{<:Real}})
    ll = 0.0
    for j in eachindex(x)
        s2 = (σ isa Real ? Float64(σ) : Float64(σ[j]))^2
        ll -= log(2π * s2) + abs2(x[j] - μ[j]) / (2 * s2)
    end
    return ll
end

# ╔═╡ 66666666-0000-0000-0000-000000000003
md"""
### 6.1 The scale

Three forms, each a different claim about the observation channel. Only one has
a free constant, so none of them is over-parameterised; they differ in what the
constant multiplies.

`σ_j = σ` — homogeneous. All components equally reliable; the model's implied
state resolution is `σ / ‖∂μ/∂s‖`, uniform over states.

`σ_j = σ * σ_env,j / σ_min` — proportional to envelope scale. Finer envelopes
are noisier, which is the standard consequence of white input noise averaged by
a filter of weight `∫|ψ|² ∝ σ²`.

`σ_j = σ_from_cloud` — computed from the point cloud under the assumption that
each point weight fluctuates by `σ_a a_p`. Carries no free constant except
`σ_a`; it is the only form that depends on the object as well as on the atom.
"""

# ╔═╡ 66666666-0000-0000-0000-000000000004
"""
    sigma_scalar(atoms, σ)

Homogeneous scale: one value for every component.
"""
sigma_scalar(atoms::Vector{Atom}, σ::Float64) = fill(σ, length(atoms))

# ╔═╡ 66666666-0000-0000-0000-000000000005
"""
    sigma_by_scale(atoms, σ, σ_ref)

Scale-proportional standard deviation, normalised so that the component whose
envelope has scale `σ_ref` receives exactly `σ`.

Components with envelope scale below `σ_ref` receive less than `σ`.
"""
sigma_by_scale(atoms::Vector{Atom}, σ::Float64, σ_ref::Float64) =
    [σ * a.σ / σ_ref for a in atoms]

# ╔═╡ 66666666-0000-0000-0000-000000000006
"""
    sigma_from_cloud(atoms, cloud, weights, pose, σa)

Per-component standard deviation implied by independent multiplicative noise on
the point weights, `δa_p ~ N(0, (σa a_p)²)`.

Returns `sqrt.(v_re .+ v_im)`-free form: a real vector of standard deviations
with `v_re[j]` and `v_im[j]` the variances of `Re μ_j` and `Im μ_j`. The two are
equal here because the point cloud is isotropic; for a general cloud return
`(v_re, v_im)` instead and keep them separate.
"""
function sigma_from_cloud(atoms::Vector{Atom}, cloud::Vector{SVector{2,Float64}},
                          weights::Vector{Float64}, pose::Pose, σa::Float64)
    P = length(cloud)
    Y = [pose(x) for x in cloud]
    var = zeros(Float64, length(atoms))
    for j in eachindex(atoms)
        acc = 0.0
        for p in 1:P
            acc += (σa * weights[p])^2 * abs2(gabor(atoms[j], Y[p]))
        end
        var[j] = acc
    end
    return sqrt.(abs(det(pose)) .* var)
end

# ╔═╡ 66666666-0000-0000-0000-000000000007
md"""
### 6.2 Implied discriminability

For two states with means `μ₁`, `μ₂` and diagonal noise, the ideal-observer
sensitivity is

$$d'^2 = \sum_j \frac{|\mu_{1,j} - \mu_{2,j}|^2}{\sigma_j^2}$$

This is the quantity to compare against a behavioural threshold; it is how the
choice of `σ` becomes a testable claim rather than a free knob.
"""

# ╔═╡ 66666666-0000-0000-0000-000000000008
"""
    dprime(μ1, μ2, σ)

Ideal-observer sensitivity for two deterministic means under independent
complex noise with per-component scale `σ`.

Returns `sqrt(Σ|μ1_j - μ2_j|²/σ_j²)`.
"""
function dprime(μ1::AbstractVector{ComplexF64}, μ2::AbstractVector{ComplexF64},
                σ::Union{Real,AbstractVector{<:Real}})
    acc = 0.0
    for j in eachindex(μ1)
        s2 = (σ isa Real ? Float64(σ) : Float64(σ[j]))^2
        acc += abs2(μ1[j] - μ2[j]) / s2
    end
    return sqrt(acc)
end

# ╔═╡ 66666666-0000-0000-0000-000000000009
@bind σ_base PlutoUI.Slider(0.001:0.001:0.2, default = 0.02, show_value = true)

# ╔═╡ 66666666-0000-0000-0000-00000000000a
@bind σa_point PlutoUI.Slider(0.0:0.05:1.0, default = 0.3, show_value = true)

# ╔═╡ 66666666-0000-0000-0000-00000000000b
begin
    pairs_to_compare = [("C, 140° arc", "C, 60° arc"),
                        ("disc, 1 pt", "disc, 5 pts"),
                        ("ellipse e=0.7", "disc, 5 pts")]
    σ_scalar_vec = sigma_scalar(atoms, σ_base)
    σ_scale_vec = sigma_by_scale(atoms, σ_base, minimum(scales))
    @printf("%-34s %8s %8s %8s\n", "pair", "scalar", "by scale", "from cloud")
    for (a, b) in pairs_to_compare
        μ1 = jets[a]
        μ2 = jets[b]
        σ_cloud_vec = sigma_from_cloud(atoms, examples[a][1], examples[a][2], identity_pose, σa_point)
        @printf("%-34s %8.2f %8.2f %8.2f\n",
                "$a vs $b",
                dprime(μ1, μ2, σ_scalar_vec),
                dprime(μ1, μ2, σ_scale_vec),
                dprime(μ1, μ2, max.(σ_cloud_vec, 1e-9)))
    end
end

# ╔═╡ 66666666-0000-0000-0000-00000000000c
md"""
### 6.3 Likelihood as a function of one state parameter

Diagnostic for how the model's evidence varies with a physical parameter,
holding `σ` fixed. The arc spans are interpolated and the log-likelihood of an
observation generated at `span = span_observed` is evaluated at each candidate.
The curvature at the maximum is the Fisher information, whose inverse gives the
model's resolution in degrees of arc.
"""

# ╔═╡ 66666666-0000-0000-0000-00000000000d
@bind span_observed PlutoUI.Slider(40.0:5.0:200.0, default = 140.0, show_value = true)

# ╔═╡ 66666666-0000-0000-0000-00000000000e
let
    spans = 40.0:2.0:200.0
    θ_arc = deg2rad(span_observed)
    pts_o, w_o = arc_cloud(1.1, θ_arc, 8)
    x = jet(atoms, pts_o, w_o, identity_pose)      # noise-free observation
    σ_vec = sigma_scalar(atoms, σ_base)
    ll = [loglik_jet(x, jet(atoms, arc_cloud(1.1, deg2rad(s), 8)..., identity_pose), σ_vec)
          for s in spans]
    i_max = argmax(ll)
    fig = Figure(size = (620, 300))
    ax = Axis(fig[1, 1]; xlabel = "arc span (deg)", ylabel = "log-likelihood", titlesize = 10,
              title = @sprintf("observed span %.0f°, peak at %.0f°", span_observed, spans[i_max]))
    lines!(ax, collect(spans), ll)
    vlines!(ax, span_observed; color = :red, linestyle = :dash, label = "true value")
    axislegend(ax; position = :lb)
    fig
end

# ╔═╡ 77777777-0000-0000-0000-000000000001
md"""
## 7. Image encoding check

The model has no pixel intermediary: a jet comes from a point cloud alone. This
section builds one anyway, as a reference. The same atoms filter a rasterised
version of the same object, and the two jets are compared component by
component.

The two paths evaluate the same integral by different quadratures:

$$\mu_j \approx \sum_p a_p\,\psi_j(y_p) \quad\text{(cloud)}\qquad
  x_j = \sum_{\text{pixels}} \rho_{p}\,\psi_j(x_{p})\,dx^2 \quad\text{(image)}$$

so the difference is the cloud's quadrature error, provided the pixel path is
converged first. Two conditions make the comparison meaningful: atoms are
evaluated at the same continuous coordinates in both paths, and the weights
satisfy `sum(weights) == sum(ρ) * dx^2 == area`.

Nothing here enters the forward model; it is a check on it.
"""

# ╔═╡ 77777777-0000-0000-0000-000000000002
"""
    rasterise(mask, extent, n; sub = 4)

Reflectance map of the region where `mask(x, y)` returns `true`.

# Arguments
- `mask`: predicate on image coordinates, in degrees.
- `extent`: half-width of the square window, in degrees.
- `n`: number of pixels per side.
- `sub`: supersampling factor per pixel; boundary pixels carry fractional
  coverage, so the rasterised area converges to the true area as `sub` grows.

# Returns
`(ρ, xs, ys, dx)`, with `ρ[iy, ix]` the reflectance at `(xs[ix], ys[iy])` and
`dx` the pixel pitch in degrees.
"""
function rasterise(mask, extent::Float64, n::Int; sub::Int = 4)
    dx = 2 * extent / n
    xs = collect(range(-extent + dx / 2, extent - dx / 2, length = n))
    ρ = zeros(Float64, n, n)
    for iy in 1:n, ix in 1:n
        c = 0
        for a in 1:sub, b in 1:sub
            x = xs[ix] + ((a - 0.5) / sub - 0.5) * dx
            y = xs[iy] + ((b - 0.5) / sub - 0.5) * dx
            c += mask(x, y) ? 1 : 0
        end
        ρ[iy, ix] = c / (sub * sub)
    end
    return ρ, xs, xs, dx
end

# ╔═╡ 77777777-0000-0000-0000-000000000003
begin
    disc_mask(R::Float64) = (x, y) -> x^2 + y^2 <= R^2
    
    ellipse_mask(a::Float64, b::Float64) = (x, y) -> (x / a)^2 + (y / b)^2 <= 1.0
    
    """
        arc_mask(R, span; thickness = 0.15, centre = π/2)
    
    Struck circular band of radius `R` and angular span `span`, matching
    `arc_cloud`. The band is rectangular in `(r, θ)`, so its area is
    `thickness * R * span` exactly, as for the cloud weights.
    """
    function arc_mask(R::Float64, span::Float64; thickness::Float64 = 0.15, centre::Float64 = π / 2)
        θ0 = centre - span / 2
        return (x, y) -> begin
            r = hypot(x, y)
            dθ = mod(atan(y, x) - θ0, 2π)
            dθ <= span && abs(r - R) <= thickness / 2
        end
    end
end

# ╔═╡ 77777777-0000-0000-0000-000000000004
"""
    encode_image(atoms, ρ, xs, ys, dx)

Jet obtained by filtering a pixel image with the same bank.

# Arguments
- `atoms`: filter bank, one `Atom` per component.
- `ρ`: reflectance, `ρ[iy, ix]` at `(xs[ix], ys[iy])`.
- `xs`, `ys`: pixel coordinates in degrees, increasing.
- `dx`: pixel pitch in degrees.

# Returns
`Vector{ComplexF64}` of length `length(atoms)`, equal to
`Σ_pixels ρ ψ_j(x_pixel) dx²`.

Atoms are evaluated at pixel centres as continuous functions; no pixel is
snapped or resampled, which keeps the comparison free of phase error.
"""
function encode_image(atoms::Vector{Atom}, ρ::Matrix{Float64},
                      xs::Vector{Float64}, ys::Vector{Float64}, dx::Float64)
    N = length(atoms)
    x = zeros(ComplexF64, N)
    for j in 1:N
        acc = zero(ComplexF64)
        for iy in eachindex(ys), ix in eachindex(xs)
            r = ρ[iy, ix]
            if r != 0.0
                acc += r * gabor(atoms[j], SVector(xs[ix], ys[iy]))
            end
        end
        x[j] = acc * dx^2
    end
    return x
end

# ╔═╡ 77777777-0000-0000-0000-000000000005
md"""
### 7.1 Rasterise and encode the example objects

The grid is chosen from the finest envelope: eight samples per carrier
wavelength at the smallest `σ`, capped for interactivity. The printed areas are
the normalisation check, since the cloud total must equal the raster total.
"""

# ╔═╡ 77777777-0000-0000-0000-000000000006
begin
    image_extent = 2.0
    n_img = 2 * ceil(Int, image_extent / (minimum(scales) * lambda_ratio / 8))
    n_img = min(max(n_img, 64), 768)
    
    image_masks = Dict(
        "disc, 1 pt"    => disc_mask(R0),
        "disc, 5 pts"   => disc_mask(R0),
        "disc, 20 pts"  => disc_mask(R0),
        "ellipse e=0.7" => ellipse_mask(R0 / sqrt(1 - 0.7^2), R0 * sqrt(1 - 0.7^2)),
        "C, 140° arc"   => arc_mask(1.1, deg2rad(140.0)),
        "C, 60° arc"    => arc_mask(1.1, deg2rad(60.0)),
    )
    
    # Jets compared against the encoder in the tables of 7.2 and section 8.
    encoded_names = ["disc, 20 pts", "ellipse e=0.7", "C, 140° arc", "C, 60° arc"]
    
    image_jets = Dict{String,Vector{ComplexF64}}()
    for n in encoded_names
        ρ, xs, ys, dx = rasterise(image_masks[n], image_extent, n_img)
        image_jets[n] = encode_image(atoms, ρ, xs, ys, dx)
        @printf("%-16s  raster area %.4f   cloud area %.4f\n",
                n, sum(ρ) * dx^2, sum(examples[n][2]))
    end
    @printf("image grid %d x %d, dx = %.4f°\n", n_img, n_img, 2 * image_extent / n_img)
end

# ╔═╡ 77777777-0000-0000-0000-000000000007
md"""
### 7.2 Per-component disagreement

Two summary columns, then the per-component error.

`max rel` is `max_j |x_j - μ_j| / |μ_j|`, which is dominated by components whose
response is small and is therefore the pessimistic reading. `max norm` is
`max_j |x_j - μ_j| / max_j |μ_j|`, the error measured against the largest
component in the jet. Per-component columns are `|x_j - μ_j| / |μ_j|`.
"""

# ╔═╡ 77777777-0000-0000-0000-000000000008
let
    ok = intersect(names, collect(keys(image_jets)))
    hdr = vcat(["object", "max rel", "max norm"], component_labels)
    rows = []
    for n in ok
        μ = jets[n]
        x = image_jets[n]
        err = [abs(x[j] - μ[j]) / max(abs(μ[j]), 1e-12) for j in eachindex(μ)]
        norm = maximum(abs.(x .- μ)) / maximum(abs.(μ))
        push!(rows, vcat([n, @sprintf("%.3f", maximum(err)), @sprintf("%.3f", norm)],
                         [@sprintf("%.3f", e) for e in err]))
    end
    Markdown.parse("| " * join(hdr, " | ") * " |\n|" * repeat(" --- |", length(hdr)) * "\n" *
                   join(["| " * join(r, " | ") * " |" for r in rows], "\n"))
end

# ╔═╡ 77777777-0000-0000-0000-000000000009
@bind compare_object Select(intersect(names, collect(keys(image_jets))), default = "C, 140° arc")

# ╔═╡ 77777777-0000-0000-0000-00000000000a
let
    μ = jets[compare_object]
    x = image_jets[compare_object]
    fig = Figure(size = (760, 680))
    
    ax1 = Axis(fig[1, 1]; title = "$(compare_object): real part", titlesize = 10,
               xticks = (1:n_components, component_labels), xticklabelsize = 7,
               ylabel = "response")
    barplot!(ax1, (1:n_components) .- 0.18, real.(μ); width = 0.34, color = :steelblue, label = "cloud (model)")
    barplot!(ax1, (1:n_components) .+ 0.18, real.(x); width = 0.34, color = :gray60, label = "image (encoder)")
    hlines!(ax1, 0.0; color = :black, linewidth = 0.6)
    axislegend(ax1; position = :rt)
    
    ax2 = Axis(fig[2, 1]; title = "$(compare_object): imaginary part", titlesize = 10,
               xticks = (1:n_components, component_labels), xticklabelsize = 7,
               ylabel = "response")
    barplot!(ax2, (1:n_components) .- 0.18, imag.(μ); width = 0.34, color = :steelblue)
    barplot!(ax2, (1:n_components) .+ 0.18, imag.(x); width = 0.34, color = :gray60)
    hlines!(ax2, 0.0; color = :black, linewidth = 0.6)
    
    err = [abs(x[j] - μ[j]) / max(abs(μ[j]), 1e-12) for j in eachindex(μ)]
    ax3 = Axis(fig[3, 1]; title = "relative error |x - μ| / |μ|", titlesize = 10,
               xticks = (1:n_components, component_labels), xticklabelsize = 7,
               ylabel = "relative error")
    barplot!(ax3, 1:n_components, err; color = :tomato)
    hlines!(ax3, [0.05]; color = :black, linestyle = :dash, linewidth = 1)
    
    rowgap!(fig.layout, 10)
    fig
end

# ╔═╡ 77777777-0000-0000-0000-00000000000b
let
    ok = intersect(names, collect(keys(image_jets)))
    lim = 1.1 * maximum([maximum(abs.(jets[n])) for n in ok])
    fig = Figure(size = (580, 400))
    ax = Axis(fig[1, 1]; xlabel = "cloud (model)", ylabel = "image (encoder)",
              title = "all objects, component by component", titlesize = 10)
    for n in ok
        scatter!(ax, abs.(jets[n]), abs.(image_jets[n]); markersize = 10, label = n)
    end
    lines!(ax, [0.0, lim], [0.0, lim]; color = :black, linestyle = :dash)
    axislegend(ax; position = :rb)
    fig
end

# ╔═╡ 77777777-0000-0000-0000-00000000000c
md"""
### 7.3 Is the reference converged?

Before reading the disagreement as a cloud error, check that the pixel path has
stopped moving. The dashed line compares each grid against the finest one
(`1024²`), the solid line against the cloud. Where the solid curve flattens,
the pixel path has converged and the remaining offset is the cloud's quadrature
error.
"""

# ╔═╡ 77777777-0000-0000-0000-00000000000d
@bind conv_object Select(collect(keys(image_masks)), default = "C, 140° arc")

# ╔═╡ 77777777-0000-0000-0000-00000000000e
let
    mask = image_masks[conv_object]
    μ = jets[conv_object]
    
    ρr, xsr, ysr, dxr = rasterise(mask, image_extent, 1024)
    x_ref = encode_image(atoms, ρr, xsr, ysr, dxr)
    
    ns = [64, 128, 256, 512]
    e_self = Float64[]
    e_cloud = Float64[]
    for n in ns
        ρ, xs, ys, dx = rasterise(mask, image_extent, n)
        x = encode_image(atoms, ρ, xs, ys, dx)
        push!(e_self, maximum(abs.(x .- x_ref)) / maximum(abs.(x_ref)))
        push!(e_cloud, maximum(abs.(x .- μ)) / maximum(abs.(μ)))
    end
    
    fig = Figure(size = (600, 380))
    ax = Axis(fig[1, 1]; xlabel = "pixels per side", ylabel = "max relative difference",
              xscale = log2, title = "encoder convergence, $(conv_object)", titlesize = 10)
    scatterlines!(ax, ns, e_self; color = :steelblue, marker = :circle, markersize = 8,
                  label = "vs 1024² (encoder)")
    scatterlines!(ax, ns, e_cloud; color = :darkorange, marker = :rect, markersize = 8,
                  label = "vs cloud (cloud error)")
    axislegend(ax; position = :lb)
    fig
end

# ╔═╡ 77777777-0000-0000-0000-00000000000f
md"""
### 7.4 Reading the result

Four outcomes are distinguishable, and only the last is a defect in the cloud.

**Both curves fall together.** The encoder is unconverged; raise `sub` or the
grid before drawing conclusions.

**Encoder curve falls, cloud curve flat and high.** The cloud, not the pixels,
limits the agreement. This is the informative case: the flat level is the
quadrature error of that object at that node count.

**Errors share a sign.** A systematic bias, as for the disc, whose equal-area
annular rule over-weights the region under the envelope peak. It cancels in
ratios and phases and will not be removed by adding nodes elsewhere.

**Errors change sign across components.** An endpoint or boundary effect, as
for the arc, where the stroke ends fall between nodes. Concentrating nodes near
the ends, or adding half-weights at the ends, reduces this term; uniform
refinement reduces it only in proportion to the spacing.

The comparison does not validate the *state* mapping — both paths use the same
`atoms` and the same object — only the quadrature that stands in for the
integral.
"""

# ╔═╡ 77777777-0000-0000-0000-0000000000a1
md"""
### 7.5 Image, state and components side by side

Three panels for one object: the raster the encoder filters, the point cloud the
model sums over, and the four bars per component ($\\Re\\mu$, $\\Re x$,
$\\Im\\mu$, $\\Im x$). Marker area in the middle panel is proportional to
$\\sqrt{a_p}$, so the visual weight of a node matches its contribution.

The first panel and the third are the same observation; the second is the state
that produced the prediction. Disagreement between the two bar pairs is what the
tables in 7.2 quantify.
"""

# ╔═╡ 77777777-0000-0000-0000-0000000000a2
"""
    object_figure(n)

Three panels for example object `n`: the rasterised image, the point cloud,
and the jet components of the state prediction against the image encoding.
"""
function object_figure(n::String)
    ρ, xs, ys, dx = rasterise(image_masks[n], image_extent, n_img)
    x = encode_image(atoms, ρ, xs, ys, dx)
    μ = jets[n]
    pts, w = examples[n]

    fig = Figure(size = (1000, 330))

    ax1 = Axis(fig[1, 1]; aspect = DataAspect(), titlesize = 10,
               title = "image, $(n_img)² px")
    # rasterise returns ρ[iy, ix]; heatmap! puts the first index on x, so transpose.
    heatmap!(ax1, xs, ys, permutedims(ρ); colormap = :grays, colorrange = (0, 1))
    hidedecorations!(ax1; label = false, ticks = false)

    ax2 = Axis(fig[1, 2]; aspect = DataAspect(), titlesize = 10,
               title = "state, $(length(pts)) nodes")
    wmax = maximum(w)
    scatter!(ax2, [pt[1] for pt in pts], [pt[2] for pt in pts];
             markersize = 5 .+ 30 .* sqrt.(w ./ wmax),
             color = :steelblue, strokecolor = :white, strokewidth = 1)
    limits!(ax2, -image_extent, image_extent, -image_extent, image_extent)
    hidedecorations!(ax2; label = false, ticks = false)

    ax3 = Axis(fig[1, 3]; titlesize = 10, ylabel = "response",
               title = "components, state vs image",
               xticks = (1:n_components, component_labels), xticklabelsize = 7,
               xticklabelrotation = 0.5)
    barplot!(ax3, (1:n_components) .- 0.27, real.(μ); width = 0.16, color = :steelblue,
             label = "Re, state")
    barplot!(ax3, (1:n_components) .- 0.09, real.(x); width = 0.16, color = :lightskyblue,
             label = "Re, image")
    barplot!(ax3, (1:n_components) .+ 0.09, imag.(μ); width = 0.16, color = :darkorange,
             label = "Im, state")
    barplot!(ax3, (1:n_components) .+ 0.27, imag.(x); width = 0.16, color = :navajowhite,
             label = "Im, image")
    hlines!(ax3, 0.0; color = :black, linewidth = 0.6)
    axislegend(ax3; position = :rt, framevisible = false, labelsize = 8)

    colgap!(fig.layout, 12)
    fig
end

# ╔═╡ 77777777-0000-0000-0000-0000000000a3
object_figure("disc, 5 pts")

# ╔═╡ 77777777-0000-0000-0000-0000000000a4
object_figure("C, 140° arc")

# ╔═╡ 88888888-0000-0000-0000-000000000001
md"""
## 8. Is the residual benign?

Component-wise relative error weights every component by its own size, so a
component near zero dominates it, and it does not say whether the bias can move
a likelihood ratio. The question that matters for a generative model is whether
the bias changes the *separation* between two hypotheses.

Write `b(s) = μ̂(s) - μ(s)` for the cloud bias against the encoded jet, and
`Σ` for the noise covariance. Two kinds of bias are harmless.

- `b(s) = g μ(s)`, a common gain. Then `Δ → (1+g)Δ` and `d'²` changes by
  `(1+g)²`. A per-component `σ_j` absorbs it, and a per-object gain is one
  parameter.
- `b` the same for both hypotheses, or depending only on the atom bank. It
  cancels in `Δ`.

What costs discriminability is the part of `b₁ - b₂` that is not proportional
to `μ₁ - μ₂`. Measured in the metric of `Σ`,

$$\theta = \frac{\lVert b_1 - b_2\rVert_\Sigma}{\lVert\mu_1-\mu_2\rVert_\Sigma},
  \qquad \frac{d'^2_{\text{with bias}}}{d'^2_{\text{without}}} = 1 + 2\theta\cos\varphi + \theta^2$$

with `φ` the angle between `b₁ - b₂` and `Δ`. The criterion is `|θ| ≪ 1` for the
pairs of interest, not small relative error per component.

Cells below: the covariance in the two forms of section 6, the gain/residual
split, then `θ` for the comparison pairs of section 6.
"""

# ╔═╡ 88888888-0000-0000-0000-000000000002
"""
    cov_jet(atoms, σ; mode = :diag)

Covariance of the jet, flattened as `(Re μ_1, …, Re μ_N, Im μ_1, …, Im μ_N)`.

# Arguments
- `atoms`: filter bank.
- `σ`: response scale; sets the overall size of the covariance.
- `mode`: `:diag` puts `σ²` on the diagonal, i.e. independent components.
  `:gram` puts `σ²` times the atom inner products, which is the covariance
  produced by independent noise before filtering; it is block diagonal between
  the real and imaginary halves but not diagonal within a half.

`:gram` requires all atoms to share one envelope centre. Its diagonal entries
are `π σ_env² σ²`, so it is not on the same scale as `:diag`; quantities that
are ratios of two distances in `Σ` are unaffected.
"""
function cov_jet(atoms::Vector{Atom}, σ::Float64; mode::Symbol = :diag)
    N = length(atoms)
    Σ = zeros(2N, 2N)
    if mode == :diag
        for j in 1:N
            Σ[j, j] = σ^2
            Σ[N+j, N+j] = σ^2
        end
        return Σ
    end
    c0 = atoms[1].c
    @assert all(a -> a.c == c0, atoms) "gram form needs a common envelope centre"
    for j in 1:N, k in 1:N
        a, b = atoms[j], atoms[k]
        q2 = a.σ^2 * b.σ^2 / (a.σ^2 + b.σ^2)
        dk = a.k - b.k
        sk = a.k + b.k
        e1 = exp(-dot(dk, dk) * q2 / 2)
        e2 = exp(-dot(sk, sk) * q2 / 2)
        Σ[j, k] = σ^2 * π * q2 * (e1 + e2)
        Σ[N+j, N+k] = σ^2 * π * q2 * (e1 - e2)
    end
    return Σ
end

# ╔═╡ 88888888-0000-0000-0000-000000000003
"""
    jet_flat(v)

Stack a complex jet into its `2N` real coordinates, real parts first.
"""
jet_flat(v::AbstractVector{<:Number}) = vcat(real.(v), imag.(v))

# ╔═╡ 88888888-0000-0000-0000-000000000004
"""
    bias_split(μ, μ̂, Σ)

Split the bias `μ̂ - μ` into a gain along `μ` and a residual orthogonal to it,
both measured in the metric of `Σ`.

# Arguments
- `μ`: model prediction.
- `μ̂`: reference (encoded) jet.
- `Σ`: noise covariance, `2N × 2N` in the ordering of `jet_flat`.

# Returns
`(g, ρ)`: the bias is `g μ + r`, and `ρ = ‖r‖_Σ / ‖μ‖_Σ`. A small `ρ` means
the disagreement is a gain and changes no `d'`.
"""
function bias_split(μ::AbstractVector{<:Number}, μ̂::AbstractVector{<:Number},
                    Σ::AbstractMatrix{<:Real})
    b = jet_flat(μ̂ .- μ)
    m = jet_flat(μ)
    S = Symmetric(Σ + 1e-10 * maximum(diag(Σ)) * I)
    μSμ = dot(m, S \ m)
    g = dot(m, S \ b) / μSμ
    r = b .- g .* m
    ρ = sqrt(max(dot(r, S \ r), 0.0) / μSμ)
    return g, ρ
end

# ╔═╡ 88888888-0000-0000-0000-000000000005
"""
    pair_bias(μ1, μ̂1, μ2, μ̂2, Σ)

Effect of the model bias on the separation of two states.

# Returns
`(θ, cosφ)`, so that `d'²` with the bias is `1 + 2θcosφ + θ²` times `d'²`
without it. `θ ≈ 0` means the pair's discriminability is unaffected.
"""
function pair_bias(μ1::AbstractVector{<:Number}, μ̂1::AbstractVector{<:Number},
                   μ2::AbstractVector{<:Number}, μ̂2::AbstractVector{<:Number},
                   Σ::AbstractMatrix{<:Real})
    b = jet_flat((μ̂1 .- μ1) .- (μ̂2 .- μ2))
    Δ = jet_flat(μ1 .- μ2)
    S = Symmetric(Σ + 1e-10 * maximum(diag(Σ)) * I)
    bb = dot(b, S \ b)
    ΔΔ = dot(Δ, S \ Δ)
    θ = sqrt(max(bb, 0.0) / ΔΔ)
    cosφ = bb <= 0.0 ? 1.0 : dot(b, S \ Δ) / sqrt(bb * ΔΔ)
    return θ, cosφ
end

# ╔═╡ 88888888-0000-0000-0000-000000000006
md"""
### 8.1 Gain and residual per object

`ρ` is the gain-free part of the bias relative to the jet, in the metric of `Σ`.
Two covariance forms are tabulated: `diag` (section 6) and `gram`. If `ρ` is
near the component-wise error, the disagreement is a gain; if it is much
smaller, it is a common scale factor that `σ` absorbs.
"""

# ╔═╡ 88888888-0000-0000-0000-00000000000d
begin
    # The disc rules all describe the same disc, so they share one reference
    # jet. Every other object is encoded under its own name.
    image_ref = Dict("disc, 1 pt" => "disc, 20 pts", "disc, 5 pts" => "disc, 20 pts")
    for n in keys(image_jets)
        image_ref[n] = n
    end
    refjet(n) = image_jets[image_ref[n]]
    collect(keys(image_ref))
end

# ╔═╡ 88888888-0000-0000-0000-000000000007
let
    Σd = cov_jet(atoms, σ_base; mode = :diag)
    Σg = cov_jet(atoms, σ_base; mode = :gram)
    ok = [n for n in names if haskey(image_ref, n)]
    hdr = ["object", "gain g", "ρ (diag)", "ρ (gram)", "max norm"]
    rows = []
    for n in ok
        μ, x = jets[n], refjet(n)
        g, ρd = bias_split(μ, x, Σd)
        _, ρg = bias_split(μ, x, Σg)
        norm = maximum(abs.(x .- μ)) / maximum(abs.(μ))
        push!(rows, [n, @sprintf("%.4f", g), @sprintf("%.4f", ρd),
                     @sprintf("%.4f", ρg), @sprintf("%.4f", norm)])
    end
    Markdown.parse("| " * join(hdr, " | ") * " |\n|" * repeat(" --- |", length(hdr)) * "\n" *
                   join(["| " * join(r, " | ") * " |" for r in rows], "\n"))
end

# ╔═╡ 41d4ed51-2918-4685-977c-666b670abd61
let
    Σd = cov_jet(atoms, σ_base; mode = :diag)
    Σg = cov_jet(atoms, σ_base; mode = :gram)
    ok = [n for n in names if haskey(image_ref, n)]
    rel = Float64[]
    ρd = Float64[]
    ρg = Float64[]
    for n in ok
        μ, x = jets[n], refjet(n)
        push!(rel, maximum(abs.(x .- μ) ./ max.(abs.(μ), 1e-12)))
        push!(ρd, bias_split(μ, x, Σd)[2])
        push!(ρg, bias_split(μ, x, Σg)[2])
    end
    fig = Figure(size = (700, 330))
    ax = Axis(fig[1, 1]; title = "component-wise error against gain-free residual", titlesize = 10,
              ylabel = "relative size", xticks = (1:length(ok), ok), xticklabelsize = 8,
              xticklabelrotation = 0.35)
    barplot!(ax, (1:length(ok)) .- 0.26, rel; width = 0.24, color = :gray60,
             label = "max |b_j|/|μ_j|")
    barplot!(ax, (1:length(ok)), ρd; width = 0.24, color = :steelblue, label = "ρ, diag")
    barplot!(ax, (1:length(ok)) .+ 0.26, ρg; width = 0.24, color = :darkorange, label = "ρ, gram")
    axislegend(ax; position = :rt, framevisible = false)
    fig
end

# ╔═╡ 88888888-0000-0000-0000-000000000008
md"""
### 8.2 Effect on discriminability

For each pair of section 6, `θ` is the bias component orthogonal to the
separation, relative to the separation itself. The last column is `d'²` with
the bias over `d'²` without it; a value near 1 means the pair's evidence is
unchanged by the quadrature error.
"""

# ╔═╡ 88888888-0000-0000-0000-000000000009
let
    Σd = cov_jet(atoms, σ_base; mode = :diag)
    hdr = ["pair", "θ", "cos φ", "d'² observed", "d'² × factor"]
    rows = []
    for (a, b) in pairs_to_compare
        (haskey(image_ref, a) && haskey(image_ref, b)) || continue
        θb, cosφ = pair_bias(jets[a], refjet(a), jets[b], refjet(b), Σd)
        d2 = dprime(jets[a], jets[b], σ_base)^2
        push!(rows, ["$a vs $b", @sprintf("%.4f", θb), @sprintf("%.2f", cosφ),
                     @sprintf("%.3f", d2), @sprintf("%.3f", d2 * (1 + 2 * θb * cosφ + θb^2))])
    end
    Markdown.parse("| " * join(hdr, " | ") * " |\n|" * repeat(" --- |", length(hdr)) * "\n" *
                   join(["| " * join(r, " | ") * " |" for r in rows], "\n"))
end

# ╔═╡ 88888888-0000-0000-0000-00000000000a
md"""
### 8.3 Residual per object, both covariance forms

A bar chart of `ρ` makes the comparison across objects immediate and shows
whether the conclusion depends on the diagonal approximation.
"""

# ╔═╡ 88888888-0000-0000-0000-00000000000b
let
    Σd = cov_jet(atoms, σ_base; mode = :diag)
    Σg = cov_jet(atoms, σ_base; mode = :gram)
    ok = [n for n in names if haskey(image_ref, n)]
    ρd = [bias_split(jets[n], refjet(n), Σd)[2] for n in ok]
    ρg = [bias_split(jets[n], refjet(n), Σg)[2] for n in ok]
    fig = Figure(size = (620, 340))
    ax = Axis(fig[1, 1]; title = "gain-free residual per object", titlesize = 10,
              ylabel = "ρ", xticks = (1:length(ok), ok), xticklabelsize = 8)
    barplot!(ax, (1:length(ok)) .- 0.18, ρd; width = 0.34, color = :steelblue, label = "diag")
    barplot!(ax, (1:length(ok)) .+ 0.18, ρg; width = 0.34, color = :darkorange, label = "gram")
    axislegend(ax; position = :rt)
    fig
end

# ╔═╡ 88888888-0000-0000-0000-00000000000c
md"""
### 8.4 Reading

`ρ ≲ 0.01` on every object means the quadrature error is a gain for practical
purposes: it rescales the whole jet and a fitted `σ` absorbs it, so `d'`
between any two hypotheses is unchanged to second order in `ρ`.

`ρ` materially above that, concentrated on one object, is the case that argues
for more nodes on that object — and the component-wise table of section 7.2
would not have shown it, because it weights components by their own size.

The split is per object and the `θ` column is per pair. A residual can be
harmless for span comparisons and harmful for rotation ones if its dependence
on the state aligns with one and not the other, so both tables are needed: the
first says whether the bias is structured like a gain, the second whether that
matters for the comparisons the model will be asked to make.
"""

# ╔═╡ 88888888-0000-0000-0000-00000000000e
md"""
### 8.5 Component-profile similarity

A jet is `16` real numbers, eight complex components. Two shapes the model
cannot tell apart produce jets that agree component by component up to a
scale; two shapes it separates produce profiles that diverge. The matrix below
correlates the profiles of four shapes, treating the `16` real and imaginary
parts as observations, so `1.0` means the two jets differ only by a
multiplicative factor and `0` means they share no component pattern.

Two discs of different radius are included because a pure size change is the
one transformation this correlation cannot see: every atom's response scales
with area, so the profile is unchanged and the entry is `1`. The two `C` shapes
are the control.
"""

# ╔═╡ 88888888-0000-0000-0000-00000000000f
begin
    sim_shapes = [
        "disc R=0.4" => disc_cloud(0.4, 4, 5),
        "disc R=0.6" => disc_cloud(0.6, 4, 5),
        "C 140°"     => arc_cloud(1.1, deg2rad(140.0), 8),
        "C 60°"      => arc_cloud(1.1, deg2rad(60.0), 9),
    ]
    sim_labels = first.(sim_shapes)
    sim_jets = [jet(atoms, c[1], c[2], identity_pose) for (_, c) in sim_shapes]
    Mprofile = hcat(jet_flat.(sim_jets)...)   # 16 x 4
    Csim = cor(Mprofile)                      # 4 x 4
end

# ╔═╡ 88888888-0000-0000-0000-000000000010
let
    n = length(sim_labels)
    fig = Figure(size = (560, 470))
    ax = Axis(fig[1, 1]; titlesize = 10, title = "component-profile correlation",
              xticks = (1:n, sim_labels), yticks = (1:n, sim_labels),
              xticklabelsize = 9, yticklabelsize = 9, xticklabelrotation = 0.4,
              yreversed = true)
    # heatmap! places M[i, j] at x[i], y[j]: the first index is the horizontal axis.
    # Transpose so matrix rows run down the figure, and reverse y so row 1 is on top.
    hm = heatmap!(ax, 1:n, 1:n, permutedims(Csim); colormap = :balance, colorrange = (-1, 1))
    for i in 1:n, j in 1:n
        text!(ax, j, i; text = @sprintf("%.2f", Csim[i, j]),
              align = (:center, :center), fontsize = 10,
              color = abs(Csim[i, j]) > 0.6 ? :white : :black)
    end
    Colorbar(fig[1, 2], hm; label = "correlation")
    fig
end

# ╔═╡ Cell order:
# ╟─2220c88e-128e-4c83-b4ec-51e848b26aeb
# ╟─11111111-0000-0000-0000-000000000001
# ╟─11111111-0000-0000-0000-000000000002
# ╟─11111111-0000-0000-0000-000000000003
# ╟─22222222-0000-0000-0000-000000000001
# ╠═22222222-0000-0000-0000-000000000002
# ╠═22222222-0000-0000-0000-000000000003
# ╠═6c9c9db1-0675-469e-a042-46781e741153
# ╠═2eb8b752-8045-48df-81b3-245b917eea03
# ╠═22222222-0000-0000-0000-000000000005
# ╠═22222222-0000-0000-0000-000000000006
# ╟─22222222-0000-0000-0000-000000000007
# ╠═22222222-0000-0000-0000-000000000008
# ╠═22222222-0000-0000-0000-000000000009
# ╠═22222222-0000-0000-0000-00000000000a
# ╠═22222222-0000-0000-0000-00000000000b
# ╠═22222222-0000-0000-0000-00000000000c
# ╠═22222222-0000-0000-0000-00000000000d
# ╠═22222222-0000-0000-0000-00000000000e
# ╠═22222222-0000-0000-0000-00000000000f
# ╟─22222222-0000-0000-0000-000000000010
# ╟─22222222-0000-0000-0000-000000000011
# ╟─33333333-0000-0000-0000-000000000001
# ╠═33333333-0000-0000-0000-000000000002
# ╠═33333333-0000-0000-0000-000000000003
# ╠═33333333-0000-0000-0000-000000000004
# ╠═33333333-0000-0000-0000-000000000005
# ╟─33333333-0000-0000-0000-000000000006
# ╠═3f22f2c0-bea5-44a1-bee5-d0ababc65d7e
# ╠═22e4bfae-7838-4e81-900a-0d552ebaff45
# ╟─44444444-0000-0000-0000-000000000001
# ╠═44444444-0000-0000-0000-000000000002
# ╠═44444444-0000-0000-0000-000000000003
# ╟─44444444-0000-0000-0000-000000000004
# ╟─44444444-0000-0000-0000-000000000005
# ╟─55555555-0000-0000-0000-000000000001
# ╠═55555555-0000-0000-0000-000000000002
# ╠═55555555-0000-0000-0000-000000000003
# ╟─55555555-0000-0000-0000-000000000004
# ╟─55555555-0000-0000-0000-000000000005
# ╠═55555555-0000-0000-0000-000000000006
# ╟─55555555-0000-0000-0000-000000000007
# ╠═55555555-0000-0000-0000-000000000008
# ╠═55555555-0000-0000-0000-000000000009
# ╟─55555555-0000-0000-0000-00000000000a
# ╟─55555555-0000-0000-0000-00000000000b
# ╠═55555555-0000-0000-0000-00000000000c
# ╟─55555555-0000-0000-0000-00000000000d
# ╟─66666666-0000-0000-0000-000000000001
# ╠═66666666-0000-0000-0000-000000000002
# ╟─66666666-0000-0000-0000-000000000003
# ╟─66666666-0000-0000-0000-000000000004
# ╟─66666666-0000-0000-0000-000000000005
# ╠═66666666-0000-0000-0000-000000000006
# ╟─66666666-0000-0000-0000-000000000007
# ╠═66666666-0000-0000-0000-000000000008
# ╠═66666666-0000-0000-0000-000000000009
# ╠═66666666-0000-0000-0000-00000000000a
# ╠═66666666-0000-0000-0000-00000000000b
# ╟─66666666-0000-0000-0000-00000000000c
# ╠═66666666-0000-0000-0000-00000000000d
# ╠═66666666-0000-0000-0000-00000000000e
# ╟─77777777-0000-0000-0000-000000000001
# ╠═77777777-0000-0000-0000-000000000002
# ╠═77777777-0000-0000-0000-000000000003
# ╠═77777777-0000-0000-0000-000000000004
# ╟─77777777-0000-0000-0000-000000000005
# ╠═77777777-0000-0000-0000-000000000006
# ╟─77777777-0000-0000-0000-000000000007
# ╟─77777777-0000-0000-0000-000000000008
# ╟─77777777-0000-0000-0000-000000000009
# ╟─77777777-0000-0000-0000-00000000000a
# ╟─77777777-0000-0000-0000-00000000000b
# ╟─77777777-0000-0000-0000-00000000000c
# ╟─77777777-0000-0000-0000-00000000000d
# ╟─77777777-0000-0000-0000-00000000000e
# ╟─77777777-0000-0000-0000-00000000000f
# ╟─77777777-0000-0000-0000-0000000000a1
# ╟─77777777-0000-0000-0000-0000000000a2
# ╟─77777777-0000-0000-0000-0000000000a3
# ╟─77777777-0000-0000-0000-0000000000a4
# ╟─88888888-0000-0000-0000-000000000001
# ╟─88888888-0000-0000-0000-000000000002
# ╟─88888888-0000-0000-0000-000000000003
# ╟─88888888-0000-0000-0000-000000000004
# ╟─88888888-0000-0000-0000-000000000005
# ╟─88888888-0000-0000-0000-000000000006
# ╟─88888888-0000-0000-0000-00000000000d
# ╟─88888888-0000-0000-0000-000000000007
# ╟─41d4ed51-2918-4685-977c-666b670abd61
# ╟─88888888-0000-0000-0000-000000000008
# ╟─88888888-0000-0000-0000-000000000009
# ╟─88888888-0000-0000-0000-00000000000a
# ╟─88888888-0000-0000-0000-00000000000b
# ╟─88888888-0000-0000-0000-00000000000c
# ╟─88888888-0000-0000-0000-00000000000e
# ╟─88888888-0000-0000-0000-00000000000f
# ╟─88888888-0000-0000-0000-000000000010
