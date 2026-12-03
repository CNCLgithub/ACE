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

"""
    $(TYPEDEF)

Carrier wavevector for an envelope of scale `s` at orientation `t`.

Magnitude is `2π/(los * s)` and direction is `t`, measured
counter-clockwise from the positive x axis.
"""
function carrier(s::Float64, t::Float64; los::Float64 = 2.5)
    l = los * s
    k = 2*pi / l
    SVector(k * cos(t), k * sin(t))
end

"""
    $(TYPEDEF)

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
