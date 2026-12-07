#################################################################################
# Core Types
#################################################################################

"""
    $(TYPEDEF)

One Generative Gabor Wavelet.

$(TYPEDFIELDS)
"""
struct GGFAtom
    "envelope center in image coordinates, in degrees."
    c::SVector{2,Float64}
    "envelope standard deviation, in degrees."
    s::Float64
    "carrier wavevector in radians per degree."
    k::SVector{2,Float64}
end

struct GGF
    wavelets::Vector{GGFAtom}
end

function GGF(geo::ReceptiveField;
             sigma_small::Float64 = 0.6,
             sigma_large::Float64 = 1.2,
             n_orientations::Int = 4,
             )
    scales = [sigma_small * geo.r, sigma_large * geo.r]
    thetas = [π * (i - 1) / n_orientations for i = 1:n_orientations]
    center = S2V(Float64(geo.x), Float64(geo.y))
    GGF(jet_bank(scales, thetas; center = center))
end

"""
    $(TYPEDSIGNATURES)

Evaluate atom `a` at image point `y`.

Returns `exp(-|y-c|²/2σ²) * exp(i k·(y-c))`, a complex number. The real part is
the even-symmetric filter (cosine carrier), the imaginary part the
odd-symmetric one (sine carrier).
"""
function gabor(a::GGFAtom, y::SVector{2,Float64})
    d = y - a.c
    env = exp(-dot(d, d) / (2 * a.s^2))
    ph = dot(a.k, d)
    return env * cis(ph)
end

"""
    $(TYPEDSIGNATURES)

Creates a bank of atoms centerd on `center`, one per (scale, orientation) pair.
Order is scale-major. `center` is in the same frame as the cloud points the
bank is evaluated on, that is, image coordinates relative to the fixation.
"""
function jet_bank(scales::Vector{Float64},
                  thetas::Vector{Float64},
                  los::Float64 = 2.5;
                  center::S2V = S2V(0., 0.))
    n = length(scales) * length(thetas)
    atoms = Vector{GGFAtom}(undef, n)
    i = 1
    for s = scales, t = thetas
        atoms[i] = GGFAtom(center, s, carrier(s, t, los))
        i += 1
    end
    return atoms
end
