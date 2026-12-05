#################################################################################
# Core Types
#################################################################################

"""
    $(TYPEDEF)

One Generative Gabor Wavelet.

$(TYPEDFIELDS)
"""
struct GGFAtom
    "envelope centre in image coordinates, in degrees."
    c::SVector{2,Float64}
    "envelope standard deviation, in degrees."
    s::Float64
    "carrier wavevector in radians per degree."
    k::SVector{2,Float64}
end

struct GGF
    wavelets::Vector{GFFAtom}
end

function GGF(geo::ReceptiveField;
             sigma_small::Float64 = 0.6,
             sigma_large::Float64 = 1.2,
             n_orientations::Int = 4,
             )
    scales = [sigma_small * geo.r, sigma_large * geo.r]
    thetas = [π * (i - 1) / n_orientations for i = 1:n_orientations]
    GGF(jet_bank(scales, thetas))
end

"""
    $(TYPEDSIGNATURES)

Evaluate atom `a` at image point `y`.

Returns `exp(-|y-c|²/2σ²) * exp(i k·(y-c))`, a complex number. The real part is
the even-symmetric filter (cosine carrier), the imaginary part the
odd-symmetric one (sine carrier).
"""
function gabor(a::GFFAtom, y::SVector{2,Float64})
    d = y - a.c
    env = exp(-dot(d, d) / (2 * a.s^2))
    ph = dot(a.k, d)
    return env * cis(ph)
end

# REVIEW: needed?
gabor(a::Atom, y::AbstractVector{<:Real}) = gabor(a, SVector{2,Float64}(y[1], y[2]))

"""
    $(TYPEDSIGNATURES)

Creates a bank of atoms all centred on the origin, one per (scale, orientation) pair.
Order is scale-major.
"""
function jet_bank(scales::Vector{Float64},
                  thetas::Vector{Float64},
                  los::Float64 = 2.5)
    n = length(scales) * length(thetas)
    atoms = Vector{GFFAtom}(undef, n)
    i = 1
    for s = scales, t = thetas
        atoms[i] = GFFAtom(S2V(0., 0.), s, carrier(s, t, los))
        i += 1
    end
    return atoms
end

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
            atoms = geom.atoms[i]
            !intersects(rf, bbox) || continue
            acc_jet!(mu_resp[:, i], rf, atoms, cloud, weights)
        end
    end

    return nothing
end

"""
    $(TYPEDSIGNATURE)

Projects objects amodal state into the visual field.

$(METHODSLIST)
"""
function graphics_state end

function graphics_state(d::Disc, fixation::SVector{2, Float32})
    x,y = d.pos - fixation
    bbox = (x-d.radius, y-d.radius, x+d.radius, y+d.radius)
    points, ws = disc_cloud(x, y, d.radius, 2, 3)
    bbox, points, ws
end

"""
    $(TYPEDSIGNATURE)

Uniform quadrature of a disc of radius `R` with `n_r` radial and `n_a` angular
points, `n_r * n_a` in total.

Points sit at the centre of equal-area annuli, so the rule is exact for
constants. Weights sum to `π R²`.
"""
function disc_cloud(x::Float64, y::Float64, R::Float64, n_r::Int, n_a::Int)
    pts = Vector{S2V}(undef, nr * na)
    w = Vector{Float64}(undef, nr * na)
    A = π * R^2
    for i in 1:n_r
        r = R * sqrt((i - 0.5) / n_r)
        for j in 1:n_a
            k = (i-1)*n_a + j
            θ = 2π * (j - 1) / n_a + (i - 1) * π / n_a
            pts[k] = SVector(x + r * cos(θ), y + r * sin(θ)))
            w[k] =  A / (n_r * n_a))
        end
    end
    return pts, w
end


function acc_jet!(resp,
                  rf::S3V,
                  atoms::Vector{GFFAtom},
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
        !contains(rf, y) || continue
        w = weights[p]
        for i = 1:na
            resp[i] += w * gabor(atoms[i], y)
        end
    end
    return nothing
end

function intersects(rf::ReceptiveField, bbox::NTuple{4, Float64})
    min_x, min_y, max_x, max_y = bbox
    min(abs(rf.x - min_x), abs(rf.x - max_x)) < rf.r &&
        min(abs(rf.y - min_y), abs(rf.y - may_y)) < rf.r
end

function contains(rf::ReceptiveField, point::S2V)
    px,py = point
    sqrt((px-rf.x)^2 + (py-rf.y)^2) < rf.r
end

"""
    $(TYPEDSIGNATURES)

Predicted jet: one complex response per atom, in the order of `atoms`.

# Arguments
- `atoms`: filter bank, one [`GFFAtom`](@ref) per component.
- `cloud`: point positions of the object nodes in the image frame
- `weights`: appearance weight per point, same length as `cloud`.
- `pose_abs_det`: The absolute determinant of the affine map.

# Returns
`Vector{ComplexF64}` of length `length(atoms)`.

Computes `|det J| * Σ_p a_p ψ_j(J x_p + t)`.
"""
function jet(atoms::Vector{GFFAtom}, cloud::Vector{S2V},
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


"""
    $(TYPEDSIGNATURES)

Carrier wavevector for an envelope of scale `s` at orientation `t`.

Magnitude is `2π/(los * s)` and direction is `t`, measured
counter-clockwise from the positive x axis.
"""
function carrier(s::Float64, t::Float64, los::Float64 = 2.5)
    l = los * s
    k = 2*pi / l
    SVector(k * cos(t), k * sin(t))
end
