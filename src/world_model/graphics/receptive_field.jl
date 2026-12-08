# ==============================================================================
# Pure Julia Receptive Field Geometry & Forward Model
# ==============================================================================

struct ReceptiveField
    x::Float32
    y::Float32
    r::Float32
end

include("ggf.jl")

"""
    $(TYPEDEF)

An array of Generative Receptive Fields (GFFs).

$(TYPEDFIELDS)
"""
struct RFArray
    fields::Vector{ReceptiveField}
    filters::Vector{GGF}
end

import Base.length

function Base.length(x::RFArray)
    length(x.fields)
end

# TODO: untangle includes
include("ggf_rendering.jl")

"""
    $(TYPEDSIGNATURES)

One Gabor bank per field, with the default Gabor parameters.
"""
function gabor_bank(fields::Vector{ReceptiveField})
    filters = Vector{GGF}(undef, length(fields))
    @inbounds for i in eachindex(fields)
        filters[i] = GGF(fields[i])
    end
    return filters
end

function gabor_receptive_fields(image_shape::Tuple{Int, Int}; kwargs...)
    return generate_tiered_receptive_fields(image_shape; kwargs...)
end

function generate_receptive_fields(image_shape::Tuple{Int, Int};
                                   rf_floor_ratio::Float64 = 0.0078,
                                   ecc_scale_ratio::Float64 = 0.0707,
                                   packing::Float64 = 1.5,
                                   max_radius_ratio::Float64 = 1.0)::RFArray
    w, h = image_shape
    diag = sqrt(Float64(w^2 + h^2))
    r_max = Float64(diag * max_radius_ratio)
    b_fov = Float64(diag * rf_floor_ratio)
    ecc_scale = Float64(diag * ecc_scale_ratio)

    field_radius(d) = b_fov * (1.0 + d / ecc_scale)

    fields = ReceptiveField[]
    sizehint!(fields, 512)

    push!(fields, ReceptiveField(0.0f0, 0.0f0, Float32(b_fov)))

    d = 0.0
    while true
        b = field_radius(d)
        d_next = d + packing * b
        if d_next >= r_max
            break
        end
        d = d_next
        b = field_radius(d)
        count = max(1, ceil(Int, 2.0 * π * d / (packing * b)))
        for j in 0:(count - 1)
            theta = Float32(j * (2.0 * π / count))
            x = Float32(d * cos(theta))
            y = Float32(d * sin(theta))
            push!(fields, ReceptiveField(x, y, Float32(b)))
        end
    end

    return RFArray(fields, gabor_bank(fields))
end

"""
    generate_tiered_receptive_fields(image_shape; kwargs...) -> RFArray

Fixation-centerd mosaic in two tiers. Inside radius `r_fov` the field radius is
constant at `b_fov`. Outside it grows as a power law of the excess eccentricity,

    b(d) = b_fov * (1 + (d - r_fov) / E_2)^alpha      for d > r_fov

clamped above at `b_max`, so that `b` and the spacing `packing(d) * b` are
continuous at `d = r_fov`.

Ring spacing may grow with eccentricity,

    packing(d) = min(packing + packing_growth * d, packing_max)

so that fields in the periphery are farther apart as well as larger. Set
`packing_growth = 0.0` to disable it.

# Arguments

- `image_shape::Tuple{Int, Int}`: `(width, height)`; only the diagonal is used.

# Keyword arguments

- `rf_floor_ratio::Float64 = 0.0078`: `b_fov` as a fraction of the diagonal.
- `fovea_ratio::Float64 = 0.0354`: island radius `r_fov`, fraction of diagonal.
- `ecc_scale_ratio::Float64 = 0.0707`: `E_2`, fraction of the diagonal.
- `alpha::Float64 = 3.0`: growth exponent outside the island.
- `b_max_ratio::Float64 = 0.0354`: cap on the field radius, fraction of diagonal.
- `packing::Float64 = 1.5`: ring spacing in units of `b` at the fovea.
- `packing_growth::Float64 = 0.0`: increase of `p` per unit eccentricity.
- `packing_max::Float64 = 2.5`: cap on `p`. Above 2.0 the periphery is not tiled.
- `max_radius_ratio::Float64 = 1.0`: outer limit, fraction of the diagonal.

# Returns

`RFArray` of fields of `(x, y, r)` relative to the fixation at the origin,
each with its Gabor bank. Fields are not clipped to the canvas.
"""
function generate_tiered_receptive_fields(image_shape::Tuple{Int, Int};
                                          rf_floor_ratio::Float64 = 0.0078,
                                          fovea_ratio::Float64 = 0.0354,
                                          ecc_scale_ratio::Float64 = 0.0707,
                                          alpha::Float64 = 3.0,
                                          b_max_ratio::Float64 = 0.1,
                                          packing::Float64 = 1.5,
                                          packing_growth::Float64 = 0.0,
                                          packing_max::Float64 = 2.5,
                                          max_radius_ratio::Float64 = 1.0)::RFArray
    w, h = image_shape
    diag = sqrt(Float64(w^2 + h^2))
    r_max = Float64(diag * max_radius_ratio)
    r_fov = Float64(diag * fovea_ratio)
    b_fov = Float64(diag * rf_floor_ratio)
    b_max = Float64(diag * b_max_ratio)
    ecc_scale = Float64(diag * ecc_scale_ratio)

    if b_max < b_fov
        throw(ArgumentError("b_max_ratio must be at least rf_floor_ratio"))
    end

    if packing_max < packing
        throw(ArgumentError("packing_max must be at least packing"))
    end

    function field_radius(d::Float64)::Float64
        if d <= r_fov
            return b_fov
        end
        excess = (d - r_fov) / ecc_scale
        grown = b_fov * (1.0 + excess)^alpha
        return min(grown, b_max)
    end

    function ring_packing(d::Float64)::Float64
        return clamp(packing + packing_growth * d, 0.1, packing_max)
    end

    fields = ReceptiveField[]
    sizehint!(fields, 4096)
    push!(fields, ReceptiveField(0.0f0, 0.0f0, Float32(b_fov)))

    d = 0.0 # ring radius
    b = field_radius(d) # radius of field
    p = ring_packing(d) # spacing between fields on ring
    while true
        d += p * b
        if d >= r_max
            break
        end
        b = field_radius(d)
        p = ring_packing(d)
        count = max(1, ceil(Int, 2.0 * π * d / (p * b)))
        for j in 0:(count - 1)
            theta = Float32(j * (2.0 * π / count))
            x = Float32(d * cos(theta))
            y = Float32(d * sin(theta))
            push!(fields, ReceptiveField(x, y, Float32(b)))
        end
    end

    return RFArray(fields, gabor_bank(fields))
end



"""
    circle_circle_intersection(x1, y1, r1, x2, y2, r2) -> Float32

Exact analytical intersection area between two circles.
"""
@inline function circle_circle_intersection(x1::Float32, y1::Float32, r1::Float32,
                                            x2::Float32, y2::Float32, r2::Float32)::Float32
    d = hypot(x2 - x1, y2 - y1)

    # Case 1: Disjoint
    (d >= r1 + r2) && return 0.0f0

    # Case 2: One circle fully inside the other
    if d <= abs(r1 - r2)
        r_min = min(r1, r2)
        return Float32(π * r_min^2)
    end

    # Case 3: Lens overlap
    r1_sq = r1 * r1
    r2_sq = r2 * r2
    d_sq = d * d

    eps_val = 1.0f-8
    alpha = acos(clamp((d_sq + r1_sq - r2_sq) / (2.0f0 * d * r1 + eps_val), -1.0f0, 1.0f0))
    beta  = acos(clamp((d_sq + r2_sq - r1_sq) / (2.0f0 * d * r2 + eps_val), -1.0f0, 1.0f0))
    term  = (-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2)

    i = r1_sq * alpha + r2_sq * beta - 0.5f0 * sqrt(max(0.0f0, term))
    max(i, 0f0)
end

"""
    predict_rf_stats!(means, vars, fixation, geom, objects)

In-place evaluation of receptive field Gaussian RGB statistics.
Zero heap allocations.
"""
function predict_rf_stats!(means::Matrix{Float32},
                           vars::Matrix{Float32},
                           mu_rgb::MVector{3, Float32},
                           var_rgb::MVector{3, Float32},
                           fixation::SVector{2, Float32},
                           geom::RFArray,
                           objects::AbstractVector{<:Disc})
    n_rf = length(geom.fields)
    n_obj = length(objects)
    bg_color = SVector{3, Float32}(0.0f0, 0.0f0, 0.0f0)
    # Default object color (1, 1, 1)
    obj_color = SVector{3, Float32}(1.0f0, 1.0f0, 1.0f0)


    covered_area = 0.0f0

    @inbounds for i in 1:n_rf
        rf = geom.fields[i]
        rf_x = rf.x + fixation[1]
        rf_y = rf.y + fixation[2]
        rf_r = rf.r
        rf_area = Float32(π * rf_r^2)

        covered_area = 0.0f0
        fill!(mu_rgb, 0.0f0)
        fill!(var_rgb, 0.0f0)

        for j in 1:n_obj
            obj = objects[j]
            # Disc coordinates and equivalent radius
            overlap = circle_circle_intersection(rf_x, rf_y, rf_r,
                                                 Float32(obj.pos[1]), Float32(obj.pos[2]), Float32(obj.radius))
            covered_area += overlap
            mu_rgb += overlap * obj_color
        end

        bg_area = max(0.0f0, rf_area - covered_area)
        mu_rgb += bg_area * bg_color

        mu_rgb *= 1.0 / rf_area

        # Compute variance across covered objects and background
        # for j in 1:n_obj
        #     obj = objects[j]
        #     overlap = circle_circle_intersection(rf_x, rf_y, rf_r,
        #                                          Float32(obj.pos[1]), Float32(obj.pos[2]), Float32(obj.radius))
        #     diff = obj_color - mu_rgb
        #     var_rgb += overlap * (diff .* diff)
        # end
        # diff_bg = bg_color - mu_rgb
        # var_rgb = (var_rgb + bg_area * (diff_bg .* diff_bg)) / rf_area

        for c in 1:3
            # interpreted as psi and kappa of beta dist.
            means[i, c] = mu_rgb[c]
            # vars[i, c] = max(var_rgb[c], 0.01f0) # Minimum variance floor
        end
    end
    return nothing
end

const log_2pi = Float32(log(2.0 * π))

"""
    rf_logpdf(obs, means, vars) -> Float64
"""
function rf_logpdf(obs::AbstractMatrix{Float32}, means::Matrix{Float32}, vars::Matrix{Float32})::Float64
    n_rf, n_channels = size(obs)
    total_logpdf = 0.0f0

    @inbounds for c in 1:n_channels
        for i in 1:n_rf
            # normal pdf
            diff = obs[i, c] - means[i, c]
            v = vars[i, c]
            lp = -0.5f0 * (log_2pi + log(v) + (diff * diff) / v)
            total_logpdf += lp
        end
    end
    Float64(total_logpdf)
    # result = Float64(total_logpdf)
    # @printf "logpdf %.2f \n" result
    # # error()
    # result
end

const BETA_LOG = 1f-3
SIGMA_Y  = 0.1f0
@inline logread(x) = log(x + BETA_LOG)

function rf_logpdf(obs::AbstractMatrix{Float32}, means::Matrix{Float32})::Float64
    ll = 0.0f0
    for i in axes(means, 1), c in 1:3
        x = max(obs[i, c], -BETA_LOG + 1f-6)
        r = logread(x) - logread(means[i, c])
        ll -= 0.5f0 * (r / SIGMA_Y)^2
        ll -= log(sqrt(2f0 * π) * SIGMA_Y)
        ll -= log(x + BETA_LOG)
    end
    return Float64(ll)
end

# ==============================================================================
# Jet Observation Model
# ==============================================================================

"""
    $(TYPEDSIGNATURES)

Number of jet components per field, `length(scales) * n_orientations`.
"""
function n_atoms(bank::RFArray)
    if isempty(bank.filters)
        error("cannot query the atom count of an empty RFArray")
    end
    return length(bank.filters[1].wavelets)
end

"""
    $(TYPEDSIGNATURES)

Per-component response standard deviation, as an `n_atoms × n_fields` matrix in
the layout of `RFGraphics.means_buf`.

The scale of component `j` is proportional to its envelope scale,
`sigmas[j, i] = noise_scale * s_j`, the consequence of white input noise
averaged by a filter of energy `∫|ψ|² ∝ s²`.
"""
function response_sigmas(bank::RFArray, noise_scale::Float64)
    n_fields = length(bank.fields)
    n_comp = n_atoms(bank)
    sigmas = Matrix{Float64}(undef, n_comp, n_fields)
    @inbounds for i = 1:n_fields
        atoms = bank.filters[i].wavelets
        for j = 1:n_comp
            sigmas[j, i] = noise_scale * atoms[j].s
        end
    end
    return sigmas
end

"""
    $(TYPEDSIGNATURES)

Log-density of an observed jet field under independent complex Gaussian noise.

`obs`, `means` and `sigmas` are all `n_atoms × n_fields`. The real and
imaginary parts of each component are independent normals of standard deviation
`σ_j = sigmas[j, i]`, so the density of the `2N` real coordinates is

    log p = -Σ_j [ log(2πσ_j²) + |x_j - μ_j|² / (2σ_j²) ].
"""
function jet_logpdf(obs::AbstractMatrix{ComplexF64},
                    means::AbstractMatrix{ComplexF64},
                    sigmas::AbstractMatrix{Float64})::Float64
    if size(obs) != size(means)
        error("observation and prediction must have the same shape")
    end
    if size(obs) != size(sigmas)
        error("observation and noise scale must have the same shape")
    end

    for k in eachindex(sigmas)
        if sigmas[k] <= 0.0
            error("response scale must be positive")
        end
    end

    n_comp, n_fields = size(obs)
    ll = 0.0
    @inbounds for i = 1:n_fields
        for j = 1:n_comp
            s2 = sigmas[j, i]^2
            ll -= log(2 * π * s2)
            ll -= abs2(obs[j, i] - means[j, i]) / (2 * s2)
        end
    end
    return ll
end
