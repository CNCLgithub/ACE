export init_viz!,
    paint!,
    paint_state,
    paint_masks,
    jet_colour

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

Colour of one field's jet: hue is the dominant carrier orientation, saturation
its coherence, value the response magnitude.

`u = Σ_j |z_j|² (cos 2θ_j, sin 2θ_j)` sums each component's energy along the
orientation circle doubled in angle, because a Gabor pair at `θ` and `θ + π` is
the same filter. The resultant length `|u| / Σ_j |z_j|²` lies in `[0, 1]`: one
orientation dominates (near 1, a contour) or the energy is spread evenly over
orientations (near 0, an edge-free or texture-filled field, drawn grey).

The doubled-angle mean `½ atan(u₂, u₁)` is in `[-π/2, π/2)`; it is wrapped into
`[0, π)` before it becomes the hue, so the wheel repeats twice over the
orientation circle.

# Keyword arguments
- `gain`: multiplies the RMS modulus before clamping to `[0, 1]`.
- `gamma`: exponent applied to the clamped magnitude. `1` is linear in
  amplitude, `0.5` is linear in energy.
- `saturation`, `value`: if given, override the computed channels and keep the
  hue. Used to draw a saturated version of the same colour as a ring.
"""
function jet_colour(atoms::AbstractVector{GGFAtom},
                    jet::AbstractVector{ComplexF64};
                    gain::Float64 = 1.0,
                    gamma::Float64 = 1.0,
                    saturation::Union{Nothing, Float64} = nothing,
                    value::Union{Nothing, Float64} = nothing)
    n = min(length(atoms), length(jet))
    if n == 0
        return S3V(0.0, 0.0, 0.0)
    end

    u1 = 0.0
    u2 = 0.0
    e_tot = 0.0
    energy = 0.0
    @inbounds for j in 1:n
        e = abs2(jet[j])
        energy += e
        e_tot += e
        θ = atan(atoms[j].k[2], atoms[j].k[1])
        u1 += e * cos(2θ)
        u2 += e * sin(2θ)
    end

    rms = sqrt(energy / n)
    if value === nothing
        v = clamp(gain * rms, 0.0, 1.0)^gamma
    else
        v = value
    end

    if e_tot <= 0.0
        return S3V(v, v, v)
    end

    coh = clamp(sqrt(u1^2 + u2^2) / e_tot, 0.0, 1.0)
    if saturation !== nothing
        coh = saturation
    end

    θ = 0.5 * atan(u2, u1)
    if θ < 0.0
        θ += π
    end
    hue = 360.0 * θ / π

    c = Colors.RGB(Colors.HSV(hue, coh, v))
    return S3V(c.r, c.g, c.b)
end

"""
    $(TYPEDSIGNATURES)

Paints receptive fields in pure Julia without calling Python or JAX.

The forward model produces one complex response per (scale, orientation)
component and field. Three renderings of the jet are available:

- `:mean` paints each disc with the grey level
  `clamp(gain * RMS modulus, 0, 1)` of that field's jet.
- `:components` paints it with the mean real part of the jet, the analogue of
  the old per-channel mean.
- `:colour` paints it with [`jet_colour`](@ref): hue is the dominant
  orientation, saturation its coherence, brightness the RMS modulus. Fields
  blind to orientation come out grey, so the grey scale of `:mean` survives as
  the brightness channel and the hue carries the orientation of the contour the
  field sees.

# Keyword arguments
- `fixation`: the point the mosaic is drawn around, in world coordinates. If
  `nothing`, `graphics.fixation` is used. Painting never writes the fixation
  back, so a caller can render a frame at a fixation other than the one the
  model currently holds.
- `objects`: the scene to render. If `nothing`, `graphics.state.objects`.
- `normalise`: `:none` uses `gain` as given; `:peak` divides by the largest RMS
  modulus over the mosaic first, so that the pane uses the full range whatever
  the response scale of the forward model.
- `gamma`: exponent on the normalised magnitude, applied in `:colour` mode only.
  `0.5` compresses the dynamic range across the eccentricity gradient.
"""
function paint_receptive_fields!(graphics::RFGraphics;
                                mode::Symbol = :mean,
                                gain::Float64 = 1.0,
                                fill_opacity::Float64 = 0.7,
                                stroke_opacity::Float64 = 0.3,
                                fixation::Union{Nothing, AbstractVector{<:Real}} = nothing,
                                objects::Union{Nothing, AbstractVector{<:Object}} = nothing,
                                normalise::Symbol = :none,
                                gamma::Float64 = 1.0)

    # 1. Forward model evaluation in pure Julia (in-place into pre-allocated buffers)
    if fixation === nothing
        fix_v = S2V32(graphics.fixation)
    else
        fix_v = S2V32(fixation)
    end
    if objects === nothing
        scene_objects = graphics.state.objects
    else
        scene_objects = objects
    end

    predict_rf_stats!(graphics.means_buf,
                      fix_v,
                      graphics.fields,
                      scene_objects)

    fields = graphics.fields.fields
    n_rf = length(fields)
    fix_x = fix_v[1]
    fix_y = fix_v[2]

    means = graphics.means_buf

    # 2. Response scale
    scale = gain
    if normalise === :peak
        peak = 0.0
        @inbounds for i in 1:n_rf
            peak = max(peak, jet_level(view(means, :, i)))
        end
        if peak > 0.0
            scale = gain / peak
        end
    elseif normalise !== :none
        error("unknown normalise $(normalise); use :none or :peak")
    end

    # 3. Render each receptive field
    @inbounds for i in 1:n_rf
        rf = fields[i]
        rf_pos_r = SVector{3, Float32}(rf.x + fix_x, rf.y + fix_y, rf.r)
        jet = view(means, :, i)
        stroke_color = S3V(1.0, 1.0, 1.0)

        if mode === :mean
            v = clamp(scale * jet_level(jet), 0.0, 1.0)
            rgb = S3V(v, v, v)
        elseif mode === :components
            c = clamp(scale * sum(real, jet) / length(jet), 0.0, 1.0)
            rgb = S3V(c, c, c)
        elseif mode === :colour
            atoms = graphics.fields.filters[i].wavelets
            rgb = jet_colour(atoms, jet; gain = scale, gamma = gamma)
            stroke_color = jet_colour(atoms, jet; gain = scale, gamma = gamma,
                                      saturation = 1.0, value = 1.0)
        else
            error("unknown mode $(mode); use :mean, :components or :colour")
        end

        # Filled receptive field circle
        paint!(rf_pos_r, rgb; opacity=fill_opacity, mode=:fill)

        # Boundary stroke
        if stroke_opacity > 0.0
            paint!(rf_pos_r, stroke_color;
                   opacity=stroke_opacity, mode=:stroke, line_width=1.0)
        end
    end

    return nothing
end

"""
    paint_state(graphics::RFGraphics, scene::WorldState; mode=:mean, show_objects=false, canvas_dims=(400.0, 400.0), back_color="black", normalise=:none, gamma=1.0, fixation=nothing, ret_finish=true)

Renders one frame of the receptive-field mosaic. `graphics.state` is set to
`scene`, but `graphics.fixation` is left untouched: the fixation the pane is
drawn at is `fixation` when given and `graphics.fixation` otherwise.

`graphics.fixation` is written by the particle filter, whose `time_kernel` calls
[`sync_scene`](@ref) once per particle, so after a perception step it holds the
fixation of whichever particle was sampled last. A pane must therefore be
rendered with an explicit `fixation`; otherwise it shows the mosaic at that
leftover point rather than at the fixation the observation was drawn at.
"""
function paint_state(graphics::RFGraphics,
                     scene::WorldState;
                     mode::Symbol = :mean,
                     show_objects::Bool = false,
                     canvas_dims::Tuple{Float64, Float64} = (400.0, 400.0),
                     back_color::String = "black",
                     fill_opacity::Float64 = 0.7,
                     stroke_opacity::Float64 = 0.3,
                     normalise::Symbol = :none,
                     gamma::Float64 = 1.0,
                     fixation::Union{Nothing, AbstractVector{<:Real}} = nothing,
                     ret_finish::Bool = true)
    sync_scene(graphics, scene)
    
    d = init_viz!(canvas_dims[1], canvas_dims[2], back_color)
    
    if show_objects
        for obj in scene.objects
            paint!(obj, S3V(0.8, 0.8, 0.8), 0.3)
        end
    end

    paint_receptive_fields!(graphics; mode=mode,
                            fill_opacity=fill_opacity,
                            stroke_opacity=stroke_opacity,
                            normalise=normalise,
                            gamma=gamma,
                            fixation=fixation,
                            objects=scene.objects)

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
