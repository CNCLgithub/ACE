export WorldModel, WorldState, Object, Disc


abstract type Object end

struct Disc <: Object
    pos::S2V
    vel::S2V
    radius::Float64
end

"""
    $(TYPEDEF)

A Landolt C: an annular ring of outer radius `radius` and stroke thickness
`thickness`, with a gap of angular width `gap_angle` (radians) centered on
`gap_direction` (radians, counter-clockwise from +x).

$(TYPEDFIELDS)
"""
struct LandoltC <: Object
    "center of the ring in world coordinates"
    pos::S2V
    "orientation of the C along x+"
    theta::Float64
    "Size of the long axis"
    height::Float64
    "Size of the short axis"
    width::Float64
    "angular width of the gap, in radians"
    gap_width::Float64
    "direction the gap faces, in radians CCW from x+ in canonical object frame"
    gap_direction::Float64
    "stroke thickness of the ring"
    thickness::Float64
end

abstract type MotionModel end
abstract type GraphicsModel end

@kwdef struct WorldModel
    motion::MotionModel
    graphics::GraphicsModel
end

struct WorldState
    objects::Vector{Object}
end

include("motion.jl")
include("graphics/graphics.jl")
include("gen.jl")
include("trace.jl")
include("visuals.jl")

