export paint_state, coverage_density, relevance_grid

################################################################################
# Fixation-terrain visualisation
#
# The fixation controller maximises the coverage term
#
#     p(f) = sum_i w_i exp(-||x_i - f||^2 / (2 sigma^2))
#
# over gaze position f, where x_i are the task-relevance support points and w_i
# their masses (`attention_map`), and `sigma` is `GDFixation.sigma_fovea`. This
# is the term of the controller's objective that depends on position, and the
# ascent `f <- f + (m(f) - f)` moves the fixation toward the mixture mean, so the
# same function that is drawn here is the one the optimiser climbs. The motor
# penalties are omitted because they are state-dependent (they reference
# `f_prev` and `v_prev`) and are not part of the landscape.
#
# The functions below render `p` normalised by its maximum over the pane:
# `p / p_max` is 1 at the brightest support point and falls toward 0, so
# brightness is comparable between frames and does not depend on the number of
# targets. White hairlines mark the half-maximum and the 5% contours.
################################################################################

"""
    relevance_grid(targets, weights, sigma, bounds; n = 48)
        -> (Matrix{Float64}, Float64)

Sample `p` on an `n x n` lattice over `bounds = (x0, y0, x1, y1)` and return the
table `p / p_max`, together with `p_max`. Entry `[i, j]` corresponds to the cell
centre `(x0 + (i - 0.5) dx, y0 + (j - 0.5) dy)`. Cells with no positive weight
are `NaN`; when no cell has positive weight the table is all `NaN` and `p_max`
is `NaN`.
"""
function relevance_grid(targets::AbstractVector{S2V},
                        weights::AbstractVector{Float64},
                        sigma::Float64,
                        bounds::Tuple{Float64, Float64, Float64, Float64};
                        n::Int = 48)
    x0, y0, x1, y1 = bounds
    cw = (x1 - x0) / n
    ch = (y1 - y0) / n
    table = fill(NaN, n, n)
    pmax = 0.0
    @inbounds for j in 1:n
        yc = y0 + (j - 0.5) * ch
        for i in 1:n
            xc = x0 + (i - 0.5) * cw
            p = coverage_density(targets, weights, sigma, xc, yc)
            if p > 0.0
                table[i, j] = p
                pmax = max(pmax, p)
            end
        end
    end

    if pmax > 0.0
        @inbounds for k in eachindex(table)
            isnan(table[k]) && continue
            table[k] /= pmax
        end
    end

    return table, pmax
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
    paint_relevance_map!(drawing, prot, state; grid=48)

Fill the pane with `p` sampled on a `grid x grid` lattice, shaded by
`p / p_max`: brightest at the support point of largest mass, dark away from the
targets, never clipped. Cells of `NaN` (no positive weight) are left unpainted.
White hairlines mark the half-maximum and the 5% contours of `p`.
"""
function paint_relevance_map!(drawing,
                              prot::GDFixation,
                              state::GDFixationState;
                              grid::Int = 48)
    isempty(state.targets) && return nothing

    x0 = Float64(prot.bounds[1][1])
    y0 = Float64(prot.bounds[1][2])
    x1 = Float64(prot.bounds[2][1])
    y1 = Float64(prot.bounds[2][2])

    sigma = Float64(prot.sigma_fovea)
    table, pmax = relevance_grid(state.targets, state.weights, sigma,
                                 (x0, y0, x1, y1); n = grid)
    (isnan(pmax) || pmax <= 0.0) && return nothing

    cw = (x1 - x0) / grid
    ch = (y1 - y0) / grid

    for j in 1:grid
        for i in 1:grid
            value = table[i, j]
            isnan(value) && continue
            r, g, bl = heat_color(value)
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

    # Contours: cell edges where a level is crossed, restricted to the
    # half-maximum and the 5% level so the pane carries two hairlines rather
    # than one ring per grid step.
    @layer begin
        setopacity(0.40)
        sethue(1.0, 1.0, 1.0)
        setline(0.006 * min(x1 - x0, y1 - y0))
        for level in (0.5, 0.05), i in 1:(grid - 1), j in 1:grid
            a = table[i, j]
            c = table[i + 1, j]
            (isnan(a) || isnan(c)) && continue
            ((a - level) * (c - level) > 0) && continue
            xl = x0 + i * cw
            Luxor.line(Luxor.Point(xl, -(y0 + (j - 1) * ch)),
                       Luxor.Point(xl, -(y0 + j * ch)), :stroke)
        end
        for level in (0.5, 0.05), j in 1:(grid - 1), i in 1:grid
            a = table[i, j]
            c = table[i, j + 1]
            (isnan(a) || isnan(c)) && continue
            ((a - level) * (c - level) > 0) && continue
            yl = y0 + j * ch
            Luxor.line(Luxor.Point(x0 + (i - 1) * cw, -yl),
                       Luxor.Point(x0 + i * cw, -yl), :stroke)
        end
    end
    return nothing
end

"""
    paint_fixation_overlay!(drawing, prot, state)

Draw the current fixation (white cross), the proposal (magenta circle), the
task-relevance support points (grey, radius proportional to weight), a green
arrow along the ascent direction `m(f) - f` at the current fixation scaled to
`sigma` world units, and a text block with the coverage log-loss at both
positions in nats plus the gain and the saccade threshold. The fixation is a
filled white cross over a dark disc, drawn after the field so that it cannot be
confused with the shading.
"""
function paint_fixation_overlay!(drawing,
                                 prot::GDFixation,
                                 state::GDFixationState)
    isempty(state.targets) && return nothing

    fix_x = Float64(state.fixation[1])
    fix_y = Float64(state.fixation[2])
    pro_x = Float64(state.proposal[1])
    pro_y = Float64(state.proposal[2])
    sigma = Float64(prot.sigma_fovea)

    l_fix = coverage_log_loss(state.targets, state.weights, sigma, fix_x, fix_y)
    l_pro = coverage_log_loss(state.targets, state.weights, sigma, pro_x, pro_y)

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
    # half-maximum contour is already drawn by the field.
    @layer begin
        setopacity(0.55)
        sethue(0.0, 0.0, 0.0)
        Luxor.circle(Luxor.Point(fix_x, -fix_y), 0.105 * ref, :fill)
        setopacity(1.0)
        sethue(1.0, 1.0, 1.0)
        # Arm length and stroke width as fractions of the field extent. The
        # stroke was 0.020 * ref, five times the hairline the cross needs at
        # this pane size; 0.007 keeps the arms visible without filling the
        # dark disc they are drawn on.
        arm = 0.075 * ref
        thi = 0.007 * ref
        Luxor.box(Luxor.Point(fix_x, -fix_y), 2 * arm, thi, :fill)
        Luxor.box(Luxor.Point(fix_x, -fix_y), thi, 2 * arm, :fill)
        setline(0.010 * ref)
        Luxor.circle(Luxor.Point(fix_x, -fix_y), sigma, :stroke)
    end

    # Ascent direction of the coverage term alone, one `sigma` long. This is the
    # first step of the optimiser with the motor penalties removed, so a proposal
    # that does not move is separable from a flat field.
    @layer begin
        m = mixture_mean(state.targets, state.weights, sigma,
                         SVector{2, Float32}(fix_x, fix_y))
        dx = m[1] - fix_x
        dy = m[2] - fix_y
        nrm = hypot(dx, dy)
        if nrm > 1.0e-6
            ux = dx / nrm
            uy = dy / nrm
            setopacity(1.0)
            sethue(0.30, 1.0, 0.40)
            setline(0.018 * ref)
            Luxor.line(Luxor.Point(fix_x, -fix_y),
                       Luxor.Point(fix_x + ux * sigma, -(fix_y + uy * sigma)), :stroke)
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
        text(@sprintf("L(fix)  %6.3f nats", l_fix),
             Luxor.Point(lx, ly), halign = :left, valign = :top)
        text(@sprintf("L(prop) %6.3f nats", l_pro),
             Luxor.Point(lx, ly + dy), halign = :left, valign = :top)
        text(@sprintf("gain %6.3f", state.gain),
             Luxor.Point(lx, ly + 2dy), halign = :left, valign = :top)
    end
    return nothing
end

"""
    paint_state(f::MentalModule{<:GDFixation}, ret_finish=true; kwargs...)

Pane showing the coverage density `p` the fixation controller ascends,
normalised by its maximum over the pane: white at the support point of largest
mass, black away from the targets. White cross: current fixation. Magenta ring:
the fixation the optimiser would commit to. White circle of radius `sigma`: the
kernel width. Green arrow: ascent direction `m(f) - f` at the current fixation,
one `sigma` long. Grey rings: relevance support points, radius proportional to
mass.
"""
function paint_state(f::MentalModule{<:GDFixation},
                     ret_finish::Bool = true;
                     canvas_dims::Union{Nothing, Tuple{Vararg{Real, 2}}} = nothing,
                     back_color::String = "black",
                     grid::Int = 48,
                     ppd::Float64 = 1.0)
    prot, state = mparse(f)
    # The pane defaults to the extent of `prot.bounds`, the same coordinates the
    # relevance map and the overlay are drawn in. A fixed default such as
    # `(400.0, 400.0)` silently decouples the pane from the field whenever the
    # bounds are not pixel-sized.
    dims = canvas_dims === nothing ? pane_extent(prot.bounds) : canvas_dims
    drawing = init_viz!(dims[1], dims[2], back_color; ppd = ppd)
    paint_relevance_map!(drawing, prot, state; grid = grid)
    paint_fixation_overlay!(drawing, prot, state)
    ret_finish && finish()
    return drawing
end
