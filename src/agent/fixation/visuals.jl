export paint_state, foveal_loss, relevance_grid

################################################################################
# Fixation-terrain visualisation
#
# The fixation controller minimises the weighted foveal loss
#
#     L(f) = sum_i w_i ||x_i - f|| / sum_i w_i
#
# over gaze position f, where x_i are the task-relevance support points and w_i
# their masses (`attention_map`). There is no kernel width: the objective is the
# weighted geometric median of the support points, and L is a length in world
# units. The functions below render L quantised into bands of `band` world
# units, together with the current fixation and the candidate the optimiser
# proposes, so that a fixation which fails to move can be attributed either to
# the shape of L (a perceptual or relevance defect) or to the controller's gate.
#
# Brightness is absolute and monotone in L: a cell at L = 0 is white, at
# L = 2 band it is a mid tone, and it darkens towards black as L grows, without
# ever being clipped to black. The compression is `exp(-L / (2 band))`, the
# exponential that the earlier `exp(-L / span)` display used, but with the scale
# in world units instead of the arena diagonal, so brightness is comparable
# across frames and tracks the contour spacing. `sigma_fovea` sets the band
# spacing (default `band = sigma_fovea / 2`); it does not enter the objective.
################################################################################

"""
    foveal_loss(targets, weights, x, y) -> Float64

`sum_i w_i ||x_i - (x, y)|| / sum_i w_i`, the objective of
`foveal_loss_and_grad!` normalised by the total weight. Units are world units,
so the value is a distance in degrees. Returns `NaN` when no weight is positive.
"""
function foveal_loss(targets::AbstractVector{S2V},
                     weights::AbstractVector{Float64},
                     x::Float64,
                     y::Float64)
    loss = 0.0
    wsum = 0.0
    @inbounds for i in eachindex(targets)
        w = weights[i]
        w <= 0 && continue
        dx = Float64(targets[i][1]) - x
        dy = Float64(targets[i][2]) - y
        loss += w * sqrt(dx * dx + dy * dy)
        wsum += w
    end
    return wsum > 0 ? loss / wsum : NaN
end

"""
    default_band(prot) -> Float64

Contour spacing in world units. Half the fovea width, so that the ring drawn by
`paint_fixation_overlay!` is the contour at `2 band`.
"""
function default_band(prot::GDFixation)
    s = Float64(prot.sigma_fovea)
    return s > 0 ? 0.5 * s : 4.0
end

"""
    relevance_grid(targets, weights, bounds, band; n = 48) -> Matrix{Float64}

Sample `foveal_loss` on an `n x n` lattice over `bounds = (x0, y0, x1, y1)` and
return `L / band`, unclipped. Entry `[i, j]` corresponds to the cell centre
`(x0 + (i - 0.5) dx, y0 + (j - 0.5) dy)`. Cells with no positive weight are
`NaN`. The table is not rescaled, so values are comparable across frames.
"""
function relevance_grid(targets::AbstractVector{S2V},
                        weights::AbstractVector{Float64},
                        bounds::Tuple{Float64, Float64, Float64, Float64},
                        band::Float64;
                        n::Int = 48)
    x0, y0, x1, y1 = bounds
    cw = (x1 - x0) / n
    ch = (y1 - y0) / n
    b = max(band, eps(Float64))
    table = fill(NaN, n, n)
    @inbounds for j in 1:n
        yc = y0 + (j - 0.5) * ch
        for i in 1:n
            xc = x0 + (i - 0.5) * cw
            l = foveal_loss(targets, weights, xc, yc)
            isnan(l) && continue
            table[i, j] = l / b
        end
    end
    return table
end

"Colour ramp: black -> indigo -> magenta -> orange -> pale yellow."
const HEAT_STOPS = ((0.00, 0.02, 0.02, 0.05),
                    (0.30, 0.16, 0.05, 0.35),
                    (0.55, 0.60, 0.10, 0.45),
                    (0.80, 0.90, 0.45, 0.10),
                    (1.00, 1.00, 0.97, 0.72))

function heat_color(value::Float64)
    v = clamp(value, 0.0, 1.0)
    for k in 1:(length(HEAT_STOPS) - 1)
        lo = HEAT_STOPS[k]
        hi = HEAT_STOPS[k + 1]
        if v <= hi[1]
            f = (v - lo[1]) / (hi[1] - lo[1])
            return (lo[2] + f * (hi[2] - lo[2]),
                    lo[3] + f * (hi[3] - lo[3]),
                    lo[4] + f * (hi[4] - lo[4]))
        end
    end
    top = HEAT_STOPS[end]
    return (top[2], top[3], top[4])
end

"""
    paint_relevance_map!(drawing, prot, state; grid=48, band=NaN, span=NaN)

Fill the pane with `foveal_loss` sampled on a `grid x grid` lattice, shaded by
`exp(-L / span)`: white near the support points, dark at the pane edges, never
clipped. `span` defaults to the half-diagonal of the bounds, the compression the
original exponential display used; smaller values darken the pane faster. Cells of `NaN` (no positive weight) are left
unpainted. White hairlines mark the contours `L = band` and `L = 2 band` only.
`band` defaults to `default_band(prot)`; it sets the contour spacing and not the
shading.
"""
function paint_relevance_map!(drawing,
                              prot::GDFixation,
                              state::GDFixationState;
                              grid::Int = 48,
                              band::Float64 = NaN,
                              span::Float64 = NaN)
    isempty(state.targets) && return nothing

    x0 = Float64(prot.bounds[1][1])
    y0 = Float64(prot.bounds[1][2])
    x1 = Float64(prot.bounds[2][1])
    y1 = Float64(prot.bounds[2][2])

    b = isnan(band) ? default_band(prot) : band
    table = relevance_grid(state.targets, state.weights,
                           (x0, y0, x1, y1), b; n = grid)
    cw = (x1 - x0) / grid
    ch = (y1 - y0) / grid
    # Shading scale, in world units. Default: half-diagonal of the bounds.
    sp = isnan(span) ? 0.5 * hypot(x1 - x0, y1 - y0) : span

    for j in 1:grid
        for i in 1:grid
            value = table[i, j]
            isnan(value) && continue
            r, g, bl = heat_color(exp(-value * b / sp))
            cx = x0 + (i - 0.5) * cw
            cy = y0 + (j - 0.5) * ch
            @layer begin
                setopacity(1.0)
                sethue(r, g, bl)
                # Slight overlap hides seams between cells.
                Luxor.box(Luxor.Point(cx, -cy), cw + 0.0125 * cw, ch + 0.0125 * ch, :fill)
            end
        end
    end

    # Contours: cell edges where the band index changes, restricted to the two
    # levels `L = band` and `L = 2 band` so the pane does not fill with rings.
    @layer begin
        setopacity(0.45)
        sethue(1.0, 1.0, 1.0)
        setline(0.006 * min(x1 - x0, y1 - y0))
        for i in 1:(grid - 1)
            for j in 1:grid
                a = table[i, j]
                c = table[i + 1, j]
                (isnan(a) || isnan(c)) && continue
                min(floor(a), 2.0) == min(floor(c), 2.0) && continue
                xl = x0 + i * cw
                Luxor.line(Luxor.Point(xl, -(y0 + (j - 1) * ch)),
                           Luxor.Point(xl, -(y0 + j * ch)), :stroke)
            end
        end
        for j in 1:(grid - 1)
            for i in 1:grid
                a = table[i, j]
                c = table[i, j + 1]
                (isnan(a) || isnan(c)) && continue
                min(floor(a), 2.0) == min(floor(c), 2.0) && continue
                yl = y0 + j * ch
                Luxor.line(Luxor.Point(x0 + (i - 1) * cw, -yl),
                           Luxor.Point(x0 + i * cw, -yl), :stroke)
            end
        end
    end
    return nothing
end

"""
    paint_fixation_overlay!(drawing, prot, state)

Draw the current fixation (white cross), the proposal (magenta circle), the
task-relevance support points (grey, radius proportional to weight), a green
arrow along the descent direction `-grad L(fix)` one band long, and a text block
with `L` at both positions in degrees plus the gain and the saccade threshold. The
fixation is a filled white cross over a dark disc, drawn after the field so that
it cannot be confused with the shading.
"""
function paint_fixation_overlay!(drawing,
                                 prot::GDFixation,
                                 state::GDFixationState)
    isempty(state.targets) && return nothing

    fix_x = Float64(state.fixation[1])
    fix_y = Float64(state.fixation[2])
    pro_x = Float64(state.proposal[1])
    pro_y = Float64(state.proposal[2])

    l_fix = foveal_loss(state.targets, state.weights, fix_x, fix_y)
    l_pro = foveal_loss(state.targets, state.weights, pro_x, pro_y)
    band = default_band(prot)

    # Pane decorations are sized as fractions of the field extent: the drawing
    # is in world units, so fixed point sizes do not survive a change of scale.
    # The extents are taken as differences of the bounds, since `bounds[1]` is
    # the lower corner and is normally negative; using it directly gives a
    # negative `ref`, and negative line widths and radii draw nothing.
    x0 = Float64(prot.bounds[1][1])
    y0 = Float64(prot.bounds[1][2])
    x1 = Float64(prot.bounds[2][1])
    y1 = Float64(prot.bounds[2][2])
    half_w = 0.5 * (x1 - x0)
    half_h = 0.5 * (y1 - y0)
    ref = 2.0 * min(half_w, half_h)

    # Support points
    @layer begin
        setopacity(0.9)
        for i in eachindex(state.targets)
            x = state.targets[i][1]
            y = state.targets[i][2]
            radius = 0.033 * ref + 0.166 * ref * state.weights[i]
            sethue(0.75, 0.75, 0.75)
            setline(1.0)
            Luxor.circle(Luxor.Point(x, -y), radius, :stroke)
        end
    end

    # Proposal
    @layer begin
        sethue(1.0, 0.2, 0.9)
        setline(0.027 * ref)
        Luxor.circle(Luxor.Point(pro_x, -pro_y), 0.150 * ref, :stroke)
    end

    # Current fixation: a filled crosshair over a dark disc, so that it stays
    # legible both on the bright part of the field and on the dark rim, plus the
    # ring at `2 band` (the outer contour).
    @layer begin
        setopacity(0.55)
        sethue(0.0, 0.0, 0.0)
        Luxor.circle(Luxor.Point(fix_x, -fix_y), 0.105 * ref, :fill)
        setopacity(1.0)
        sethue(1.0, 1.0, 1.0)
        arm = 0.105 * ref
        thi = 0.020 * ref
        Luxor.box(Luxor.Point(fix_x, -fix_y), 2 * arm, thi, :fill)
        Luxor.box(Luxor.Point(fix_x, -fix_y), thi, 2 * arm, :fill)
        setline(0.010 * ref)
        Luxor.circle(Luxor.Point(fix_x, -fix_y), 2.0 * band, :stroke)
    end

    # Descent direction of the coverage term alone, one band long. It shows the
    # direction the fixation would take without the motion penalties and the
    # clamp, so a proposal that does not move is separable from a flat field.
    @layer begin
        grad = MVector{2, Float32}(0.0f0, 0.0f0)
        foveal_loss_and_grad!(grad, SVector{2, Float32}(fix_x, fix_y),
                              state.targets, state.weights)
        nrm = sqrt(Float64(grad[1])^2 + Float64(grad[2])^2)
        if nrm > 1.0e-6
            ux = -Float64(grad[1]) / nrm
            uy = -Float64(grad[2]) / nrm
            setopacity(1.0)
            sethue(0.30, 1.0, 0.40)
            setline(0.018 * ref)
            Luxor.line(Luxor.Point(fix_x, -fix_y),
                       Luxor.Point(fix_x + ux * band, -(fix_y + uy * band)), :stroke)
        end
    end

    # Readout, anchored to the top-left corner of the field. The font is sized
    # in canvas points from the drawing width, not in world units: `ref` is
    # expressed in world units and multiplies by `ppd` when drawn, so a fixed
    # fraction of `ref` becomes 0.17 * 60 * 16 = 163 pt at `ppd = 16`.
    @layer begin
        sethue(1.0, 1.0, 1.0)
        fontsize(0.001 * drawing.width)
        lx = x0 + 0.10 * ref
        ly = -y1 + 0.08 * ref
        dy = 0.06 * ref
        text(@sprintf("L(fix)  %6.3f deg", l_fix),
             Luxor.Point(lx, ly), halign = :left, valign = :top)
        text(@sprintf("L(prop) %6.3f deg", l_pro),
             Luxor.Point(lx, ly + dy), halign = :left, valign = :top)
        text(@sprintf("gain %6.3f", state.gain),
             Luxor.Point(lx, ly + 2dy), halign = :left, valign = :top)
    end
    return nothing
end

"""
    paint_state(f::MentalModule{<:GDFixation}, ret_finish=true; kwargs...)

Pane showing the weighted foveal loss the fixation controller minimises, in
bands of `band` world units (white = 0, black = 2 band). White cross: current
fixation. Magenta ring: the fixation the optimiser would commit to. White circle
of radius `2 band`: the second contour. Green arrow: descent direction of the
coverage term at the current fixation, one band long. Grey rings: relevance
support points, radius proportional to mass.
"""
function paint_state(f::MentalModule{<:GDFixation},
                     ret_finish::Bool = true;
                     canvas_dims::Union{Nothing, Tuple{Vararg{Real, 2}}} = nothing,
                     back_color::String = "black",
                     grid::Int = 48,
                     band::Float64 = NaN,
                     span::Float64 = NaN,
                     ppd::Float64 = 1.0)
    prot, state = mparse(f)
    # The pane defaults to the extent of `prot.bounds`, the same coordinates the
    # relevance map and the overlay are drawn in. A fixed default such as
    # `(400.0, 400.0)` silently decouples the pane from the field whenever the
    # bounds are not pixel-sized.
    dims = canvas_dims === nothing ? pane_extent(prot.bounds) : canvas_dims
    drawing = init_viz!(dims[1], dims[2], back_color; ppd = ppd)
    paint_relevance_map!(drawing, prot, state;
                         grid = grid, band = band, span = span)
    paint_fixation_overlay!(drawing, prot, state)
    ret_finish && finish()
    return drawing
end
