export WorldModel, WorldState, Object, Disc


abstract type Object end

struct Disc <: Object
    pos::S2V
    vel::S2V
    radius::Float64
end

"""
    $(TYPEDEF)

A Landolt C: a rectangle of long edge `height` and short edge `width` drawn as
a stroked outline of thickness `thickness`, interrupted by a gap of length
`gap_width` (arc length along the boundary) in one of its long edges.

The convention is that of the upright letter: with `theta = 0` the long axis is
vertical and the gap faces left. `theta` is the rotation of the object
counter-clockwise from that upright pose, and `gap_direction` is measured
counter-clockwise from the object's local -x axis, so `0` is left, `pi/2` down,
`pi` right and `3pi/2` up. The world direction of the gap is therefore
`theta - gap_direction` measured counter-clockwise from +x; the two
parameterisations `(theta, gap_direction)` and `(theta + pi, gap_direction + pi)`
denote the same shape.

$(TYPEDFIELDS)
"""
struct LandoltC <: Object
    "center of the ring in world coordinates"
    pos::S2V
    "rotation of the long axis counter-clockwise from vertical, in radians"
    theta::Float64
    "length of the long axis, vertical when theta = 0"
    height::Float64
    "length of the short axis"
    width::Float64
    "angular width of the gap, in radians"
    gap_width::Float64
    "direction the gap faces, in radians CCW from -x in the object frame (0 left, pi/2 down, pi right, 3pi/2 up)"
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

import Base.length

Base.length(ws::WorldState) = length(ws.objects)

include("motion.jl")
include("graphics/graphics.jl")
include("gen.jl")
include("trace.jl")
include("visuals.jl")

