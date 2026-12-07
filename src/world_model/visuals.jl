export init_viz!,
    paint!,
    paint_state,
    paint_masks

import Colors

function init_viz!(w::Float64, h::Float64,
                   back_color="black")
    d = Drawing(w, h, :svg)
    origin()
    background(back_color)
    return d
end

function paint_state(ws::WorldState, wm::WorldModel, ret_finish=true)
    x, y = wm.motion.dimensions
    d = init_viz!(x, y)
    n = length(ws.objects)
    for i = 1:n
        x = ws.objects[i]
        paint!(x, S3V(1,1,1))
    end
	ret_finish && finish()
	return d
end

# function paint_masks(masks::AbstractArray{Mask}, wm::WorldModel)
#     x, y = wm.dimensions
#     d = init_viz!(x, y)
#     n = length(masks)
#     for i = 1:n
#         paint!(masks[i])
#     end
# 	finish()
# 	return d
# end


# function paint!(shp::Rectangle, pos::S2V, hue::Float64,
#                 opacity=1.0, size_scale::Float64=1.0)
#     # TODO: fix color space
#     color = Colors.MSC(hue)
#     point = Luxor.Point(pos[1], -pos[2])
#     w = 2*shp.hw*size_scale
#     h = 2*shp.hh*size_scale
#     # Isolate the rotation for a specific object
#     @layer begin
#         setopacity(opacity)
#         sethue(color)
#         translate(point)
#         rotate(shp.angle) 
#         Luxor.box(Luxor.Point(0,0), w, h, :fill)
#     end
#     return nothing
# end

function paint!(d::Disc, color::AbstractVector = [0, 0, 0],
                opacity=1.0, size_scale::Float64=1.0)
    color = Colors.RGB(color...)
    point = Luxor.Point(d.pos[1], -d.pos[2])
    radius = size_scale * d.radius
    @layer begin
        setopacity(opacity)
        sethue(color)
        translate(point)
        Luxor.circle(Luxor.Point(0, 0), radius, :fill)
    end
    return nothing
end

# function paint!(mask::Mask, opacity=1.0)
#     color = Colors.MSC(rad2deg(mask.hsv))
#     point = Luxor.Point(mask.pos[1], -mask.pos[2])
#     w, h = mask.extents
#     @layer begin
#         setopacity(opacity)
#         sethue(color)
#         Luxor.box(point,
#                   mask.fill_ratio*w,
#                   mask.fill_ratio*h,
#                   :fill)
#         Luxor.box(point, w, h, :stroke)
#     end
#     return nothing
# end


"""
    paint!(rf::AbstractVector{<:Real}, color::S3V; opacity=1.0, mode=:fill, line_width=1.0)
"""
function paint!(rf::AbstractVector{<:Real},
                color::S3V = [0.0, 0.0, 0.0];
                opacity::Float64 = 1.0,
                mode::Symbol = :fill,
                line_width::Float64 = 1.0)
    point = Luxor.Point(rf[1], -rf[2])
    radius = Float64(rf[3])
    c = Colors.RGB(clamp.(color, 0.0, 1.0)...)
    
    @layer begin
        setopacity(opacity)
        sethue(c)
        if mode === :fill
            Luxor.circle(point, radius, :fill)
        elseif mode === :stroke
            setline(line_width)
            Luxor.circle(point, radius, :stroke)
        elseif mode === :fillstroke
            setline(line_width)
            Luxor.circle(point, radius, :fillstroke)
        end
    end
    return nothing
end

"""
    $(TYPEDSIGNATURES)

Root-mean-square modulus over the components of one field's jet.
"""
function jet_level(jet::AbstractVector{ComplexF64})
    energy = 0.0
    @inbounds for j in eachindex(jet)
        energy += abs2(jet[j])
    end
    return sqrt(energy / length(jet))
end

"""
    $(TYPEDSIGNATURES)

Paints receptive fields in pure Julia without calling Python or JAX.

The forward model produces one complex response per (scale, orientation)
component and field. `:mean` paints each disc with the grey level
`clamp(gain * RMS modulus, 0, 1)` of that field's jet; `:components` paints it
with the mean real part of the jet, the analogue of the old per-channel mean.
"""
function paint_receptive_fields!(graphics::RFGraphics;
                                mode::Symbol = :mean,
                                gain::Float64 = 1.0,
                                fill_opacity::Float64 = 0.7,
                                stroke_opacity::Float64 = 0.3)

    # 1. Forward model evaluation in pure Julia (in-place into pre-allocated buffers)
    fix_v = SVector{2, Float32}(graphics.fixation)
    predict_rf_stats!(graphics.means_buf,
                      fix_v,
                      graphics.fields,
                      graphics.state.objects)

    fields = graphics.fields.fields
    n_rf = length(fields)
    fix_x = fix_v[1]
    fix_y = fix_v[2]

    means = graphics.means_buf

    # 2. Render each receptive field
    @inbounds for i in 1:n_rf
        rf = fields[i]
        rf_pos_r = SVector{3, Float32}(rf.x + fix_x, rf.y + fix_y, rf.r)
        jet = view(means, :, i)

        if mode === :mean
            v = clamp(gain * jet_level(jet), 0.0, 1.0)
            rgb = S3V(v, v, v)
        elseif mode === :components
            c = clamp(gain * sum(real, jet) / length(jet), 0.0, 1.0)
            rgb = S3V(c, c, c)
        else
            error("unknown mode $(mode); use :mean or :components")
        end

        # Filled receptive field circle
        paint!(rf_pos_r, rgb; opacity=fill_opacity, mode=:fill)

        # Boundary stroke
        if stroke_opacity > 0.0
            paint!(rf_pos_r, S3V(1.0, 1.0, 1.0);
                   opacity=stroke_opacity, mode=:stroke, line_width=1.0)
        end
    end

    return nothing
end

"""
    paint_state(graphics::RFGraphics, scene::WorldState; mode=:mean, show_objects=false, canvas_dims=(400.0, 400.0), back_color="black", ret_finish=true)
"""
function paint_state(graphics::RFGraphics,
                     scene::WorldState;
                     mode::Symbol = :mean,
                     show_objects::Bool = false,
                     canvas_dims::Tuple{Float64, Float64} = (400.0, 400.0),
                     back_color::String = "black",
                     fill_opacity::Float64 = 0.7,
                     ret_finish::Bool = true)
    sync_scene(graphics, scene)
    
    d = init_viz!(canvas_dims[1], canvas_dims[2], back_color)
    
    if show_objects
        for obj in scene.objects
            paint!(obj, S3V(0.8, 0.8, 0.8), 0.3)
        end
    end

    paint_receptive_fields!(graphics; mode=mode, fill_opacity=fill_opacity)

    ret_finish && finish()
    return d
end

# ------------------------------------------------------------------------------
# Additions: jet and cloud inspection
# ------------------------------------------------------------------------------

"""
    $(TYPEDSIGNATURES)

Draws the components of field `i` as horizontal bars centerd on the field: one
row per component, the real part above its imaginary part, lengths normalised by
the largest modulus in that jet. The row order is the atom order of the bank,
scale-major then orientation.
"""
function paint_jet!(graphics::RFGraphics, i::Int;
                    width::Float64 = 60.0,
                    row_height::Float64 = 2.0,
                    opacity::Float64 = 0.9)
    predict_rf_stats!(graphics.means_buf,
                      SVector{2, Float32}(graphics.fixation),
                      graphics.fields,
                      graphics.state.objects)

    rf = graphics.fields.fields[i]
    jet = view(graphics.means_buf, :, i)
    n_comp = length(jet)

    peak = 0.0
    for j in eachindex(jet)
        peak = max(peak, abs(jet[j]))
    end
    if peak == 0.0
        return nothing
    end

    base_x = Float64(rf.x) + Float64(graphics.fixation[1])
    base_y = -(Float64(rf.y) + Float64(graphics.fixation[2]))

    @layer begin
        setopacity(opacity)
        for j in 1:n_comp
            re = real(jet[j]) / peak
            im = imag(jet[j]) / peak
            y = base_y + (j - 1) * 2 * row_height

            sethue(Colors.RGB(0.30, 0.55, 0.85))
            Luxor.box(Luxor.Point(base_x + 0.5 * width * re, y),
                      abs(width * re), row_height, :fill)

            sethue(Colors.RGB(0.90, 0.55, 0.10))
            Luxor.box(Luxor.Point(base_x + 0.5 * width * im, y + row_height),
                      abs(width * im), row_height, :fill)
        end
    end

    return nothing
end

"""
    $(TYPEDSIGNATURES)

Draws the quadrature nodes that the forward model sums over, one dot per node.
These are the same clouds returned by `graphics_state`.
"""
function paint_cloud!(graphics::RFGraphics;
                      color::S3V = S3V(0.4, 0.9, 0.9),
                      dot_radius::Float64 = 1.0)
    fixation = SVector{2, Float32}(graphics.fixation)

    @layer begin
        sethue(Colors.RGB(clamp.(color, 0.0, 1.0)...))
        setopacity(0.9)
        for obj in graphics.state.objects
            _, cloud, _ = graphics_state(obj, fixation)
            for p in cloud
                point = Luxor.Point(p[1] + Float64(fixation[1]),
                                    -(p[2] + Float64(fixation[2])))
                Luxor.circle(point, dot_radius, :fill)
            end
        end
    end

    return nothing
end
