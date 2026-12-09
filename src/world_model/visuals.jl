export init_viz!,
    paint!,
    paint_state,
    paint_masks

import Colors

"""
    $(TYPEDSIGNATURES)

New SVG drawing whose user coordinates are `w × h` world units, rendered at
`ppd` canvas points per world unit. All panes take world units (degrees, for a
scene built from visual angles) and the same `ppd`, so they can be concatenated
side by side with their contents in register.

`ppd = 1.0` reproduces the previous behaviour, where one world unit was one
point; a 60-degree field then came out 60 pt wide and its 0.69-degree items were
sub-pixel.
"""
function init_viz!(w::Real, h::Real,
                   back_color="black"; ppd::Float64 = 1.0)
    d = Drawing(w * ppd, h * ppd, :svg)
    origin()
    background(back_color)
    scale(ppd)
    return d
end

function paint_state(ws::WorldState, wm::WorldModel, ret_finish=true;
                     ppd::Float64 = 1.0)
    x, y = wm.motion.dimensions
    d = init_viz!(x, y; ppd = ppd)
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

"""
    $(TYPEDSIGNATURES)

Strokes the Landolt C as one open path: the rectangle boundary of half extents
`height/2` and `width/2`, rotated by `theta` and interrupted by a gap of length
`gap_width` centred on `gap_direction`. ...
"""
function paint!(c::LandoltC, color::S3V = S3V(0.0, 0.0, 0.0),
                opacity::Float64 = 1.0; min_points::Float64 = 1.5,
                ppd::Float64 = 1.0)
    # The long axis is local y, so the short half extent is the local x
    # half extent that `gap_segments` expects, and the gap angle, measured
    # from local -x, is advanced by pi to the +x origin of `gap_segments`.
    hl = c.height / 2                      # half long axis, local y
    hs = c.width / 2                       # half short axis, local x
    cost = cos(c.theta)
    sint = sin(c.theta)

    segs = gap_segments(hs, hl, c.gap_width / 2, c.gap_direction + pi)

    x, y = c.pos
    to_canvas(p) = Luxor.Point(x + p[1] * cost - p[2] * sint,
                               -(y + p[1] * sint + p[2] * cost))

    c_rgb = Colors.RGB(clamp.(color, 0.0, 1.0)...)
    @layer begin
        setopacity(opacity)
        sethue(c_rgb)
        setline(max(c.thickness, min_points / ppd))
        setlinecap("butt")
        setlinejoin("miter")
        move(to_canvas(segs[1][1]))
        for seg in segs
            line(to_canvas(seg[2]))
        end
        strokepath()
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


# ------------------------------------------------------------------------------
# Receptive-field pane

"""
    $(TYPEDSIGNATURES)

Predicts the Gabor responses for the scene at `fixation` and returns the
magnitude of every component: one column per field, one row per jet component,
so `mag[j, i]` is `|mu[j, i]|` for field `i`.

The observer's observation is `field_predict(graphics)` at the observation
fixation, which calls the same `predict_rf_stats!`; with observation noise at
zero the two agree exactly, so this is what the observer sees.
"""
function energy_field_responses(graphics::RFGraphics,
                                fixation::AbstractVector{<:Real},
                                objects::AbstractVector)
    n_fields = length(graphics.fields)
    n_comp = n_atoms(graphics.fields)
    means = Matrix{ComplexF64}(undef, n_comp, n_fields)
    predict_rf_stats!(means,
                      S2V32(Float64(fixation[1]), Float64(fixation[2])),
                      graphics.fields,
                      objects)
    return abs.(means)
end

# ------------------------------------------------------------------------------

"""
    $(TYPEDSIGNATURES)

Radius of the circle about `obj.pos` that contains the object's footprint: the
radius itself for a [`Disc`](@ref), the circumscribed radius
`hypot(height/2, width/2)` for a [`LandoltC`](@ref). Used where a pane needs a
rotation-invariant extent rather than the object's exact outline.
"""
object_extent(d::Disc) = d.radius
object_extent(c::LandoltC) = hypot(c.height / 2, c.width / 2)

"""
    $(TYPEDSIGNATURES)

Extent `(w, h)` of a pane covering `bounds = ((xmin, ymin), (xmax, ymax))`, in the
same units as the bounds. Used to size a drawing from the field it displays so
that the pane and its contents cannot drift apart.
"""
pane_extent(bounds) = (Float64(bounds[2][1]) - Float64(bounds[1][1]),
                       Float64(bounds[2][2]) - Float64(bounds[1][2]))

"""
    $(TYPEDSIGNATURES)

Extent `(w, h)` spanned by the receptive-field mosaic, in the same units as the
field coordinates (degrees). The pane defaults to this so that the whole mosaic
is drawn whatever the arena size.
"""
function _mosaic_extent(graphics::RFGraphics)
    fs = graphics.fields.fields
    isempty(fs) && return (1.0, 1.0)
    x0 = minimum(Float64(rf.x) - Float64(rf.r) for rf in fs)
    x1 = maximum(Float64(rf.x) + Float64(rf.r) for rf in fs)
    y0 = minimum(Float64(rf.y) - Float64(rf.r) for rf in fs)
    y1 = maximum(Float64(rf.y) + Float64(rf.r) for rf in fs)
    return (x1 - x0, y1 - y0)
end

"""
    $(TYPEDSIGNATURES)

Paints one disc per receptive field. A field is **lit** (white) when some object
disc intersects it, and left black otherwise. No forward model is evaluated and
no jet is read: the pane answers one question, whether an object is present in
this receptive field.

The field's position in the world is `rf + fixation`, computed from the
`fixation` argument alone. Nothing is read from `graphics.fixation`, so the pane
shows the mosaic at whichever point the caller names, and it is drawn in world
coordinates, like `paint_state(ws::WorldState, wm::WorldModel)` and like the
relevance map, so the panes share one origin.

A field is lit when the distance between its centre and an object centre is less
than `rf.r + object_extent(obj)`, the sum of the field radius and the object's
bounding radius about its centre, that is, when the two footprints overlap. Set
`criterion = :centre` to light only those fields whose disc contains the object
centre, `d < rf.r`, which is stricter and marks roughly one field per object.

# Keyword arguments
- `fixation` (required): fixation point, world coordinates.
- `objects`: scene; defaults to `graphics.state.objects`.
- `criterion`: `:overlap` (default) or `:centre`.
"""
function paint_receptive_fields!(graphics::RFGraphics;
                                fixation::AbstractVector{<:Real},
                                objects::Union{Nothing, AbstractVector} = nothing,
                                criterion::Symbol = :overlap,
                                energy::Bool = true,
                                fill_gamma::Float64 = 1.0,
                                fill_opacity::Float64 = 0.85,
                                stroke_opacity::Float64 = 0.2,
                                stroke_grey::Float64 = 0.45,
                                min_points::Float64 = 1.5,
                                fill_floor::Float64 = 0.0,
                                ppd::Float64 = 1.0)
    scene_objects = objects === nothing ? graphics.state.objects : objects
    fix_x = Float64(fixation[1])
    fix_y = Float64(fixation[2])

    mags = energy_field_responses(graphics, fixation, scene_objects)
    n_comp = size(mags, 1)
    peak = maximum(mags)
    peak > 0.0 || (peak = 1.0)

    fields = graphics.fields.fields
    r_min = Float64(minimum(Float64(rf.r) for rf in fields))
    @inbounds for (i, rf) in enumerate(fields)
        cx = Float64(rf.x) + fix_x
        cy = Float64(rf.y) + fix_y
        r = Float64(rf.r)

        lit = false
        for obj in scene_objects
            d = hypot(Float64(obj.pos[1]) - cx, Float64(obj.pos[2]) - cy)
            if criterion === :overlap
                lit = d < r + Float64(object_extent(obj))
            elseif criterion === :centre
                lit = d < r
            else
                error("unknown criterion $(criterion); use :overlap or :centre")
            end
            lit && break
        end

        pos = SVector{3, Float64}(cx, cy, r)
        if energy
            e = 0.0
            for j = 1:n_comp
                e += abs2(mags[j, i])
            end
            u = clamp(sqrt(e / n_comp) / peak, 0.0, 1.0)
            # `fill_floor` is subtracted before the gamma so that fields whose
            # response is only the tail of a remote stimulus render black
            # rather than at a uniform mid grey. With `fill_floor = 0` the
            # mapping is the previous one exactly.
            u = (u - fill_floor) / (1.0 - fill_floor)
            fill_grey = clamp(u, 0.0, 1.0)^fill_gamma
        else
            fill_grey = lit ? 1.0 : 0.0
        end
        paint!(pos, S3V(fill_grey, fill_grey, fill_grey);
               opacity = fill_opacity, mode = :fill)
        # Stroke only the fields that carry a response: the outlines are drawn
        # at 0.2 opacity each and stack into a uniform grey veil wherever many
        # empty fields overlap.
        if stroke_opacity > 0.0 && fill_grey > 0.0
            # Stroke as a fraction of the smallest field radius: a fixed width
            # is meaningless once the pane is in degrees rather than pixels.
            # The width is in world units and the drawing is scaled by `ppd`,
            # so a fraction of `r_min` alone shrinks below one canvas point
            # when `ppd` is large and the snapshot is downsampled; the outline
            # then disappears. Floor it at `min_points` canvas points, as
            # `paint!(::LandoltC)` does.
            lw = max(5.0 * r_min, min_points / ppd)
            paint!(pos, S3V(stroke_grey, stroke_grey, stroke_grey);
                   opacity = stroke_opacity, mode = :stroke,
                   line_width = lw)
        end
    end
    return nothing
end

"""
    $(TYPEDSIGNATURES)

Renders one frame of the receptive-field pane: `graphics.state` is set to
`scene`, then `paint_receptive_fields!` draws the mosaic at `fixation`.

`graphics.fixation` is written by the particle filter, whose `time_kernel` calls
`sync_scene` once per particle, so after a perception step it holds the fixation
of whichever particle was sampled last. Pass `fixation` explicitly to render the
frame at the point the observation was drawn at; it is used when given and
`graphics.fixation` otherwise, and it is never written back.

`mode` is accepted and ignored, so that call sites written before the pane was
reduced to an occupancy test keep working.
"""
function paint_state(graphics::RFGraphics,
                     scene::WorldState;
                     fixation::Union{Nothing, AbstractVector{<:Real}} = nothing,
                     show_objects::Bool = false,
                     object_grey::Float64 = 0.5,
                     object_opacity::Float64 = 0.35,
                     canvas_dims::Union{Nothing, Tuple{Vararg{Real, 2}}} = nothing,
                     back_color::String = "black",
                     criterion::Symbol = :overlap,
                     energy::Bool = true,
                     fill_gamma::Float64 = 1.0,
                     fill_opacity::Float64 = 0.85,
                     stroke_opacity::Float64 = 0.2,
                     fill_floor::Float64 = 0.0,
                     mode::Symbol = :occupancy,
                     ret_finish::Bool = true,
                     ppd::Float64 = 1.0)
    sync_scene(graphics, scene)

    dims = canvas_dims === nothing ? _mosaic_extent(graphics) : canvas_dims
    d = init_viz!(Float64(dims[1]), Float64(dims[2]), back_color; ppd = ppd)

    if show_objects
        for obj in scene.objects
            paint!(obj, S3V(object_grey, object_grey, object_grey), object_opacity)
        end
    end

    fix = fixation === nothing ? S2V32(graphics.fixation) : fixation
    paint_receptive_fields!(graphics;
                            fixation = fix,
                            objects = scene.objects,
                            criterion = criterion,
                            energy = energy,
                            fill_gamma = fill_gamma,
                            fill_opacity = fill_opacity,
                            stroke_opacity = stroke_opacity,
                            fill_floor = fill_floor,
                            ppd = ppd)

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
                    opacity::Float64 = 0.9,
                    fixation::Union{Nothing, AbstractVector{<:Real}} = nothing)
    if fixation === nothing
        fix_v = S2V32(graphics.fixation)
    else
        fix_v = S2V32(fixation)
    end
    predict_rf_stats!(graphics.means_buf,
                      fix_v,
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

    base_x = Float64(rf.x) + Float64(fix_v[1])
    base_y = -(Float64(rf.y) + Float64(fix_v[2]))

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
                      dot_radius::Float64 = 1.0,
                      fixation::Union{Nothing, AbstractVector{<:Real}} = nothing)
    if fixation === nothing
        fix_v = S2V32(graphics.fixation)
    else
        fix_v = S2V32(fixation)
    end

    @layer begin
        sethue(Colors.RGB(clamp.(color, 0.0, 1.0)...))
        setopacity(0.9)
        for obj in graphics.state.objects
            _, cloud, _ = graphics_state(obj, fix_v)
            for p in cloud
                point = Luxor.Point(p[1] + Float64(fix_v[1]),
                                    -(p[2] + Float64(fix_v[2])))
                Luxor.circle(point, dot_radius, :fill)
            end
        end
    end

    return nothing
end
