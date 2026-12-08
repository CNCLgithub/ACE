
function paint_state(m::MentalModule{TargetDesignation},
                     drawing, ret_finish=true;
                     box_size::Float64 = 34.0)
    paint_target_selections!(drawing, m; box_size = box_size)
    ret_finish && finish()
    return drawing
end

function paint_target_selections!(drawing,
                                 m::MentalModule{TargetDesignation};
                                 box_size::Float64 = 34.0,
                                 target_color = Colors.RGB(0.25, 1.00, 0.25),
                                 temp::Float64 = 10.0)
    protocol, state = mparse(m)
    isempty(state.chain) && return nothing

    ntraces = length(state.chain)
    ntargets = protocol.ntarget

    # Aggregate target positions and marginal target probabilities across traces
    for tr in state.chain
        ws = get_last_state(tr)

        # Compute confidence / expected reward for this trace
        score_val = expected_reward_td_conf(protocol, tr)
        conf = clamp(exp(score_val), 0.1, 1.0)

        for i = 1:protocol.ntarget
            obj = ws.objects[i]
            pos = obj.pos
            point = Point(pos[1], -pos[2])

            # Modulate opacity & boldness by per-object target probability & overall trace confidence
            effective_alpha = clamp(conf * (1.5 / ntraces), 0.0, 1.0)

            if effective_alpha > 0.05
                @layer begin
                    sethue(target_color)
                    setopacity(effective_alpha)
                    setline(box_size * (0.03 + 0.03 * conf))
                    
                    # Draw target bounding box
                    box(point, box_size, box_size, :stroke)
                    
                    # Subtle corner/inner fill for high confidence
                    if conf > 0.6
                        setopacity(effective_alpha * 0.15)
                        box(point, box_size, box_size, :fill)
                    end
                end
            end
        end
    end
    return nothing
end

"""
    $(TYPEDSIGNATURES)

Paints the Wagner search marginal over candidate targets onto `drawing`, ...
"""
function paint_state(m::MentalModule{WagnerSearch}, drawing, ret_finish = true;
                     box_size::Float64 = 34.0)
    paint_target_marginal!(drawing, m; box_size = box_size)
    ret_finish && finish()
    return drawing
end

function paint_target_marginal!(drawing,
                                m::MentalModule{WagnerSearch};
                                box_size::Float64 = 34.0,
                                min_weight::Float64 = 0.05,
                                cold::S3V = S3V(0.20, 0.45, 1.00),
                                hot::S3V = S3V(1.00, 0.25, 0.15))
    _, state = mparse(m)
    isempty(state.chain) && return nothing
    isempty(state.target_weights) && return nothing

    ntraces = length(state.chain)
    nobjects = length(state.target_weights)

    # Posterior mean position of each object over the sampled traces.
    xs = zeros(nobjects)
    ys = zeros(nobjects)
    for tr in state.chain
        ws = get_last_state(tr)
        n = min(nobjects, length(ws.objects))
        @inbounds for i = 1:n
            xs[i] += Float64(ws.objects[i].pos[1])
            ys[i] += Float64(ws.objects[i].pos[2])
        end
    end
    xs ./= ntraces
    ys ./= ntraces

    peak = maximum(state.target_weights)
    peak > 0.0 || (peak = 1.0)
    conf = clamp(exp(state.expectation), 0.0, 1.0)

    @inbounds for i = 1:nobjects
        w = state.target_weights[i] / peak
        w < min_weight && continue

        point = Point(xs[i], -ys[i])
        r, g, b = cold + w * (hot - cold)
        opacity = clamp(conf * w, 0.0, 1.0)
        side = box_size * (0.75 + 0.25 * w)

        @layer begin
            sethue(r, g, b)
            setopacity(opacity)
            setline(box_size * (0.03 + 0.09 * w))
            box(point, side, side, :stroke)
            if w > 0.6
                setopacity(opacity * 0.15)
                box(point, side, side, :fill)
            end
        end
    end
    return nothing
end
