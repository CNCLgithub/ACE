export s_model,
    landolt_model

@gen (static) function force_prior(var::Float64)
    dx ~ normal(0., var)
    dy ~ normal(0., var)
    result::S2V = S2V(dx, dy)
    return result
end

@gen (static) function time_kernel(t::Int,
                                   prev::WorldState,
                                   wm::WorldModel)
    # predict motion
    forces ~ Gen.Map(force_prior)(prior_params(wm.motion, prev))
    next::WorldState = resolve_motion(wm.motion, prev, forces)
    # Naive prior over fixations
    fixation ~ normal_s2v(S2V(0.0, 0.0), 300.0)
    # predict receptive field statistics
    graphics = sync_scene(wm.graphics, next, fixation)
    # observe receptive fields
    observe ~ receptive_fields(graphics)
    return next
end


@gen (static) function s_model(t::Int,
                               istate::WorldState,
                               wm::WorldModel)
    states ~ Unfold(time_kernel)(t, istate, wm)
    return states
end

@gen (static) function landolt_c_prior(position::S2V, m::LandoltMotion)
    
    # position and orientation
    pos_x ~ normal(position[1], m.pos_sd)
    pos_y ~ normal(position[2], m.pos_sd)
    pos = S2V(pos_x, pos_y)
    
    # orientation: every pi/4, rotated counter-clockwise from the upright pose
    theta_step ~ uniform_discrete(0, 3)
    theta = theta_step * 0.25 * pi

    # gap parameters
    # gap : [true: small, false: big]
    small_gap ~ bernoulli(0.5)
    gap_width = small_gap ? m.gap_small : m.gap_large
    # Which long edge? 0 faces left, pi faces right in the object frame
    gap_dir ~ bernoulli(0.5)
    gap_dir_radians = gap_dir ? 0.0 : Float64(pi)

    c::LandoltC = LandoltC(pos,
                           theta,
                           m.rect_long, # height, the long edge
                           m.rect_short, # width, the short edge
                           gap_width,
                           gap_dir_radians,
                           m.thickness
                           )
    return c
end

@gen (static) function landolt_shift_prior(motion::LandoltMotion)
    d_pos_x ~ normal(0., motion.d_pos)
    d_pos_y ~ normal(0., motion.d_pos)
    d_pos = S2V(d_pos_x, d_pos_y)
    d_theta ~ normal(0., motion.d_theta)
    d_gap_dir ~ normal(0., motion.d_gap_dir)
    d_gap_width ~ normal(0., motion.d_gap_width)
    shift::LandoltShift = LandoltShift(
        d_pos, d_theta, d_gap_dir, d_gap_width
    )
    return shift
end

@gen (static) function landolt_time_kernel(t::Int,
                                           prev::WorldState,
                                           wm::WorldModel)
    # predict motion
    forces ~ Gen.Map(landolt_shift_prior)(prior_params(wm.motion, prev))
    next::WorldState = resolve_motion(wm.motion, prev, forces)
    # Naive prior over fixations
    fixation ~ normal_s2v(S2V(0.0, 0.0), 300.0)
    # predict receptive field statistics
    graphics = sync_scene(wm.graphics, next, fixation)
    # observe receptive fields
    observe ~ receptive_fields(graphics)
    return next
end

@gen (static) function landolt_model(t::Int,
                                     positions::Vector{S2V},
                                     wm::WorldModel)
    
    # "fills in" details for each object; the geometry is shared by all of
    # them, so broadcast the motion model as the second argument of the map
    geoms = Fill(wm.motion, length(positions))
    objects ~ Map(landolt_c_prior)(positions, geoms)
    istate = WorldState(objects)

    states ~ Unfold(landolt_time_kernel)(t, istate, wm)
    return (istate, states)
end
