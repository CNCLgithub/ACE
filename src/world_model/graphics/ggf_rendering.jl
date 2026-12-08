
#################################################################################
# Forward Rendering
#################################################################################


function predict_rf_stats!(mu_resp::Matrix{ComplexF64},
                           fixation::SVector{2, Float32},
                           geom::RFArray,
                           objects::AbstractVector{<:Object})


    fill!(mu_resp, 0)
    n_rf = length(geom)
    n_obj = length(objects)

    @inbounds for j = 1:n_obj
        bbox, cloud, weights = graphics_state(objects[j], fixation)
        for i = 1:n_rf
            rf = geom.fields[i]
            atoms = geom.filters[i].wavelets
            rf_intersects(rf, bbox) || continue
            acc_jet!(view(mu_resp, :, i), rf, atoms, cloud, weights)
        end
    end

    return nothing
end

"""
    $(TYPEDSIGNATURES)

Projects objects amodal state into the visual field.

$(METHODLIST)
"""
function graphics_state end

function graphics_state(d::Disc, fixation::SVector{2, Float32})
    x,y = d.pos - fixation
    bbox = (x-d.radius, y-d.radius, x+d.radius, y+d.radius)
    points, ws = disc_cloud(x, y, d.radius, 2, 3)
    bbox, points, ws
end

"""
    $(TYPEDSIGNATURES)

Uniform quadrature of a disc of radius `R` with `n_r` radial and `n_a` angular
points, `n_r * n_a` in total.

Points sit at the center of equal-area annuli, so the rule is exact for
constants. Weights sum to `π R²`.
"""
function disc_cloud(x::Float64, y::Float64, R::Float64, n_r::Int, n_a::Int)
    pts = Vector{S2V}(undef, n_r * n_a)
    w = Vector{Float64}(undef, n_r * n_a)
    A = π * R^2
    for i in 1:n_r
        r = R * sqrt((i - 0.5) / n_r)
        for j in 1:n_a
            k = (i-1)*n_a + j
            θ = 2π * (j - 1) / n_a + (i - 1) * π / n_a
            pts[k] = SVector(x + r * cos(θ), y + r * sin(θ))
            w[k] =  A / (n_r * n_a)
        end
    end
    return pts, w
end

function graphics_state(c::LandoltC, fixation::SVector{2, Float32})
    x, y = c.pos - fixation

    hl = c.height / 2   # half long axis (local y)
    hs = c.width / 2    # half short axis (local x)
    cost = cos(c.theta)
    sint = sin(c.theta)
    bbox = rect_bbox(x, y, hs, hl, cost, sint)

    # `rect_cloud` measures the gap angle from local +x, `gap_direction` from
    # local -x, and its first half extent is the local x one (the short axis).
    pts, ws = rect_cloud(x, y, hs, hl, c.gap_width, c.gap_direction + pi, cost,
                         sint, c.thickness)
    return bbox, pts, ws
end

# Axis-aligned bounding box of the full rectangle rotated by θ about (x, y).
rect_bbox(x, y, hl, hs, cθ, sθ) =
    (x - hl * abs(cθ) - hs * abs(sθ),
     y - hl * abs(sθ) - hs * abs(cθ),
     x + hl * abs(cθ) + hs * abs(sθ),
     y + hl * abs(sθ) + hs * abs(cθ))

function rect_cloud(x, y, hl, hs, gap, phi, ct, st, thickness; ds = 0.02)
    total = 2 * (2hl + 2hs) - gap
    n = max(8, ceil(Int, total / ds))
    pts = Vector{S2V}(undef, n)
    ws = fill(thickness * total / n, n)

    segs = gap_segments(hl, hs, gap / 2, phi)

    acc = 0.0
    idx = 1
    @inbounds for (a, b) in segs
        L = hypot(b[1] - a[1], b[2] - a[2])
        while idx <= n
            s = (idx - 0.5) * total / n
            s < acc + L || break
            t = (s - acc) / L
            px = a[1] + t * (b[1] - a[1])
            py = a[2] + t * (b[2] - a[2])
            pts[idx] = S2V(x + px * ct - py * st, y + px * st + py * ct)
            idx += 1
        end
        acc += L
    end
    return pts, ws
end

function gap_segments(hl, hs, hg, phi)
    tl = S2V(-hl,  hs); tr = S2V( hl,  hs)
    bl = S2V(-hl, -hs); br = S2V( hl, -hs)
    side = mod(round(Int, 2phi / pi), 4)
    side == 0 && return ((S2V( hl, -hg), br), (br, bl), (bl, tl), (tl, tr), (tr, S2V( hl,  hg)))
    side == 1 && return ((S2V( hg,  hs), tr), (tr, br), (br, bl), (bl, tl), (tl, S2V(-hg,  hs)))
    side == 2 && return ((S2V(-hl,  hg), tl), (tl, tr), (tr, br), (br, bl), (bl, S2V(-hl, -hg)))
    return ((S2V(-hg, -hs), bl), (bl, tl), (tl, tr), (tr, br), (br, S2V( hg, -hs)))
end

function acc_jet!(resp,
                  rf::ReceptiveField,
                  atoms::Vector{GGFAtom},
                  cloud::Vector{S2V},
                  weights::Vector{Float64},
                  pos_abs_det::Float64 = 1.0)
    # REVIEW: remove gaurd? 
    length(cloud) === length(weights) || error("Cloud, weights missmatch")
    length(resp) === length(atoms) ||
        error("Dimension missmatch between write buffer and atoms")
    na = length(atoms)
    for p = eachindex(cloud)
        y = cloud[p]
        rf_contains(rf, y) || continue
        w = weights[p]
        for i = 1:na
            resp[i] += w * gabor(atoms[i], y)
        end
    end
    return nothing
end

function rf_intersects(rf::ReceptiveField, bbox::NTuple{4, Float64})
    min_x, min_y, max_x, max_y = bbox
    hypot(rf.x - clamp(rf.x, min_x, max_x), rf.y - clamp(rf.y, min_y, max_y)) < rf.r
    # min(abs(rf.x - min_x), abs(rf.x - max_x)) < rf.r &&
    #     min(abs(rf.y - min_y), abs(rf.y - max_y)) < rf.r
end

function rf_contains(rf::ReceptiveField, point::S2V)
    px,py = point
    sqrt((px-rf.x)^2 + (py-rf.y)^2) < rf.r
end

"""
    $(TYPEDSIGNATURES)

Predicted jet: one complex response per atom, in the order of `atoms`.

# Arguments
- `atoms`: filter bank, one [`GGFAtom`](@ref) per component.
- `cloud`: point positions of the object nodes in the image frame
- `weights`: appearance weight per point, same length as `cloud`.
- `pose_abs_det`: The absolute determinant of the affine map.

# Returns
`Vector{ComplexF64}` of length `length(atoms)`.

Computes `|det J| * Σ_p a_p ψ_j(J x_p + t)`.
"""
function jet(atoms::Vector{GGFAtom}, cloud::Vector{S2V},
             weights::Vector{Float64}, pos_abs_det::Float64 = 1.0)
    length(cloud) === length(weights) || error("Cloud, weights missmatch")
    na = length(atoms)
    μ = zeros(ComplexF64, na)
    @inbounds for i = 1:na
        atom = atoms[i]
        acc = zero(ComplexF64)
        for p in eachindex(cloud)
            acc += weights[p] * gabor(atom, cloud[p])
        end
        μ[i] = acc
    end
    pos_abs_det .* μ
end


"""
    $(TYPEDEF)

Object-to-image affine map: `x ↦ J x + t`.

$(TYPEDFIELDS)
"""
struct Pose
    "2x2 linear transform for rotation, scale and shear"
    J::SMatrix{2,2,Float64,4}
    "translation of the object origin"
    t::SVector{2,Float64}
end

function Pose(; rotation::Float64 = 0.0, scale::Float64 = 1.0, t = SVector(0.0, 0.0))
    Pose(SMatrix{2,2}(scale * cos(rotation), -scale * sin(rotation),
                      scale * sin(rotation),  scale * cos(rotation)), SVector{2,Float64}(t))
end

(p::Pose)(x::S2V) = p.J * x + p.t

import LinearAlgebra: det
LinearAlgebra.det(p::Pose) = det(p.J)

#################################################################################
# Random
#################################################################################


"""
    $(TYPEDSIGNATURES)

Bank with every (scale, orientation) repeated at each node of an `n x n` grid of
centers spanning `[-extent, extent]²`.

Used to draw activity maps of a whole scene. Length is
`n * n * length(scales) * length(θs)`.
"""
function spatial_bank(scales::AbstractVector{<:Real}, θs::AbstractVector{<:Real},
                      extent::Float64, n::Int; λ_over_σ::Float64 = 12.0)
    xs = range(-extent, extent, length = n)
    atoms = GGFAtom[]
    for σ in scales, θ in θs, y in xs, x in xs
        push!(atoms, GGFAtom(SVector(Float64(x), Float64(y)), Float64(σ),
                             carrier(Float64(σ), Float64(θ), λ_over_σ)))
    end
    return atoms
end


"""
    $(TYPEDSIGNATURES)

Carrier wavevector for an envelope of scale `s` at orientation `t`.

Magnitude is `2π/(los * s)` and direction is `t`, measured
counter-clockwise from the positive x axis.
"""
function carrier(s::Float64, t::Float64, los::Float64 = 12.0)
    l = los * s
    k = 2*pi / l
    SVector(k * cos(t), k * sin(t))
end
