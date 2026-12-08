export MotionModel, BrownianVel,
    LandoltMotion


@kwdef struct BrownianVel <: MotionModel
    dimensions::S2V = S2V(400., 400.)
    jitter::Float64 = 1.0
    # TODO
end

function prior_params(model::BrownianVel, prev::WorldState)
    Fill(model.jitter, length(prev.objects))
end

function resolve_motion(model::BrownianVel,
                        prev::WorldState)
    n = length(prev.objects)
    new_objects = Vector{Disc}(undef, n)
    @inbounds for i = 1:n
        obj = prev.objects[i]
        new_pos, new_vel =
            resolve_oob(model.dimensions, obj.pos, obj.vel, obj.radius)
        new_objects[i] = Disc(new_pos, new_vel, obj.radius)
    end
    WorldState(new_objects)
end

function resolve_motion(model::BrownianVel,
                        prev::WorldState,
                        forces::AbstractVector{S2V})
    n = length(prev.objects)
    length(forces) === n || error("Forces length missmatch")

    new_objects = Vector{Disc}(undef, n)
    @inbounds for i = 1:n
        obj = prev.objects[i]
        vx,vy = obj.vel + forces[i]
        vel = S2V(
            clamp(vx, -13.0, 13.0),
            clamp(vy, -13.0, 13.0),
        )
        new_pos, new_vel =
            resolve_oob(model.dimensions, obj.pos, vel, obj.radius)
        new_objects[i] = Disc(new_pos, new_vel, obj.radius)
    end
    WorldState(new_objects)
end


function resolve_oob(dimensions::S2V,
                     pos::S2V,
                     vel::S2V,
                     radius::Float64)
    new_pos = (x, y) = pos + vel
    if abs(x) > 0.5 * dimensions[1] - radius
        vel = vel .* S2V(-1., 1)
        new_pos = pos + vel
    elseif abs(y) > 0.5 * dimensions[2] - radius
        vel = vel .* S2V(1, -1)
        new_pos = pos + vel
    end
    new_pos, vel
end

@kwdef struct LandoltMotion <: MotionModel
    "Scene dimensions"
    dimensions::S2V = S2V(400., 400.)
    "Position jitter"
    d_pos::Float64 = 0.1
    "Theta (orientation) jitter"
    d_theta::Float64 = 1.0
    d_gap_dir::Float64 = 1.0
    "Gap size jitter"
    d_gap_width::Float64 = 0.1
    # Nominal stimulus geometry, in the same units as `dimensions`. The
    # generative model must use the same numbers as the rendered display,
    # otherwise its prior cannot cover the stimuli; lengths are expressed per
    # unit of `stim_scale` and multiplied by `k` at construction.
    "Position prior standard deviation"
    pos_sd::Float64 = 1.0
    "Long edge"
    rect_long::Float64 = 0.69
    "Short edge"
    rect_short::Float64 = 0.23
    "Stroke thickness"
    thickness::Float64 = 0.03
    "Small gap width"
    gap_small::Float64 = 0.05
    "Large gap width"
    gap_large::Float64 = 0.08
end

struct LandoltShift
    d_pos::S2V
    d_theta::Float64
    d_gap_dir::Float64
    d_gap_width::Float64
end

function prior_params(model::LandoltMotion, prev::WorldState)
    Fill(model, length(prev.objects))
end

function resolve_motion(model::LandoltMotion,
                        prev::WorldState)
    return prev
end

function resolve_motion(model::LandoltMotion,
                        prev::WorldState,
                        forces::AbstractVector{LandoltShift})
    n = length(prev.objects)
    length(forces) === n || error("Forces length missmatch")

    new_objects = Vector{LandoltC}(undef, n)
    @inbounds for i = 1:n
        obj = prev.objects[i]
        shift = forces[i]
        new_objects[i] = LandoltC(obj, shift, model.dimensions)
    end
    WorldState(new_objects)
end

function LandoltC(prev::LandoltC, shift::LandoltShift, dims::S2V)
    # HACK: ignoring scene bounds for now
    # bbox = xxx # TODO
    # new_pos, _ =
    #     resolve_oob(model.dimensions, prev.pos, shift.dt, bbox)
    new_pos = prev.pos + shift.d_pos
    new_theta = prev.theta + shift.d_theta
    new_gap_dir = clamp(prev.gap_direction + shift.d_gap_dir, 0., 2*pi)
    new_gap_width = clamp(prev.gap_width + shift.d_gap_width, 0., 1.0)
    LandoltC(new_pos, new_theta, prev.height, prev.width,
             new_gap_width, new_gap_dir, prev.thickness)
end

# function resolve_oob(dimensions::S2V,
#                      pos::S2V,
#                      vel::S2V,
#                      radius::Float64)
#     new_pos = (x, y) = pos + vel
#     if abs(x) > 0.5 * dimensions[1] - radius
#         vel = vel .* S2V(-1., 1)
#         new_pos = pos + vel
#     elseif abs(y) > 0.5 * dimensions[2] - radius
#         vel = vel .* S2V(1, -1)
#         new_pos = pos + vel
#     end
#     new_pos, vel
# end
