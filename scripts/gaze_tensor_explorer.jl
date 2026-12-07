# gaze tensor explorer
#
# GLMakie viewer for a 3-D gaze density tensor p(x, y, t).
#   left   : cubes, one per occupied cell, up to the current time index, with
#            one polyline per subject at its (x, y, t)
#   right  : the current (x, y) slice, with the fixations inside a short window
#            around the current frame as points
#   bottom : time slider, play/pause, readout, arrow-key stepping
#
# The tensor is assumed smoothed already: a raw histogram of a few hundred
# fixations on a 10 ms grid is too sparse to render or to read.
#
#   julia --project=. "gaze tensor explorer.jl"    # needs only GLMakie

using GLMakie
using Statistics: mean, quantile, maximum
using Random: MersenneTwister

# --- parameters -------------------------------------------------------------

# Only cells above this quantile of the whole tensor are drawn. The array is of
# order 1e6 cells, all of which would be a mesh far too large to rebuild at the
# frame rate; this is the knob for sparsity.
const VOX_TAIL = 0.955

# Frames pooled into one drawn time column, by per-cell maximum. Cell shape is
# set here, not by the aspect: one column is TPOOL*tstep seconds thick and
# `cube_geometry` then gives every cell the same on-screen size on all axes, so
# cells are cubes. The box is nb = nt/TPOOL cells deep against nx wide, so this
# trades the depth of the box against the number of time layers. Maximum rather
# than mean because a per-frame gaze density is sparse: a window mean would
# erase the peaks that are the structure.
const TPOOL = 30

# Fraction of a cell removed from each edge so that neighbouring cubes read as
# separate boxes. Applied on all three axes, because a marker is one geometry.
const VOX_GAP = 0.10

# Spatial decimation on entry. 1 keeps the tensor as supplied; 2 halves both
# spatial axes by 2 x 2 block averaging, which leaves the density per unit area
# unchanged. Cube count falls by the square of this, so it is the strongest
# lever on mesh cost.
const SPATIAL_STRIDE = 2

# Per-cube alpha: the past ramps from A_OLD at the oldest drawn column to A_NEW
# at the one nearest the head, which is the monocular cue that orders the time
# axis; the head itself is nearly solid so its spatial structure reads.
const A_HEAD = 0.92f0
const A_OLD = 0.04f0
const A_NEW = 0.42f0

# Alpha of a trajectory vertex as a function of its age in units of the full
# time span.
trajectory_alpha(age) = 0.12 + 0.72 * exp(-5 * age)

# One colour per subject, cycled if there are more subjects than entries. Chosen
# against the inferno body, which is dark blue at the low end and pale yellow at
# the high end, so none of these is blue or yellow.
const SUBJ_COLORS = (
    RGBf(1.00, 1.00, 1.00),   # white
    RGBf(0.30, 0.95, 0.75),   # mint
    RGBf(1.00, 0.35, 0.65),   # pink
    RGBf(0.55, 0.80, 1.00),   # pale blue
    RGBf(0.65, 1.00, 0.35),   # lime
)

subject_color(s) = SUBJ_COLORS[mod1(s, length(SUBJ_COLORS))]

# Cropping to the occupied region: a tensor is usually stored on a grid wider
# than the region it occupies, so the box would be mostly empty. The crop uses
# the time-independent spatial marginals, so the box keeps a fixed extent as the
# slider advances and the camera never has to be re-aimed. CROP_FRAC = 0 keeps
# the full grid.
const CROP_FRAC = 0.01   # marginal mass, relative to its maximum, that counts
const CROP_PAD = 1.0     # degrees of padding kept beyond the occupied cells

# A linear colour scale over a gaze density is a fog: the distribution is heavy
# tailed and almost every cell is near zero. Show log10 density, scaled between
# these quantiles of the whole tensor.
const LOG_QUANTILES = (0.55, 0.9995)

# --- grid helpers -----------------------------------------------------------

# Spacing of a monotone axis, safe for a single sample.
cellsize(r) = length(r) > 1 ? (last(r) - first(r)) / (length(r) - 1) : 1.0

# Cell sizes, axis limits and the axis aspect that renders one cell as a cube.
# Makie's `aspect` fixes the on-screen length of each axis independently of the
# data extents, so equal on-screen cell sizes along x, y and t require
#   zlen/tspan = (xlen/xspan) * dtc/dxc
# i.e. the z axis is drawn dxc/dtc units per second. The limits are fixed rather
# than autolimited, or Axis3 would rescale the box at every slider step as the
# drawn artists change. Half a cell of margin is needed because a cube is
# centerd on its cell and a limit at the coordinate would clip it through its
# center.
function cube_geometry(xr, yr, tr, gaze)
    dx = cellsize(xr)
    dy = cellsize(yr)
    dtc = TPOOL * cellsize(tr)
    tspan = last(tr) - first(tr)

    xlim = (min(first(xr) - dx / 2, minimum(gaze.x)),
            max(last(xr) + dx / 2, maximum(gaze.x)))
    ylim = (min(first(yr) - dy / 2, minimum(gaze.y)),
            max(last(yr) + dy / 2, maximum(gaze.y)))
    # a plot side takes an interval, not a range
    zlim = (Float64(first(tr)), Float64(last(tr)))

    aspect = (
        xlim[2] - xlim[1],
        (ylim[2] - ylim[1]) * dx / dy,
        tspan * dx / dtc,
    )
    return (; dx, dy, dtc, xlim, ylim, zlim, aspect, tspan)
end

# --- data -------------------------------------------------------------------
# Replace demo_data() with your own loader. The viewer needs:
#
#   A        Array{Float32,3}, dims (nx, ny, nt). A[i, j, k] is the density at
#            (xr[i], yr[j], tr[k]).
#   xr, yr   axes in degrees of visual angle.
#   tr       time axis in seconds.
#   gaze     (x, y, t) of the fixations, in the same units and frame, plus an
#            optional `subject` vector of integer ids.
#
# In the MOT pipeline the tensor is the 0.25 deg x 0.25 deg x 10 ms histogram
# smoothed at sigma = 1.2 deg / 1.2 deg / 26.25 ms, cropped to the screen.

function stationary_gauss!(B, cx, cy, xr, yr, sx, sy)
    gx = exp.(-((xr .- cx) ./ sx) .^ 2 ./ 2)
    gy = exp.(-((yr .- cy) ./ sy) .^ 2 ./ 2)
    B .+= gx .* transpose(gy)
    return B
end

function demo_data(; nx = 65, ny = 41, nt = 300, ntargets = 4, nsubjects = 3,
                   dwell_frames = 60)
    rng = MersenneTwister(1)

    xr = range(-8.0, 8.0, length = nx)
    yr = range(-5.0, 5.0, length = ny)
    tr = range(0.0, 3.0, length = nt)
    dt = step(tr)

    # Targets on elliptic orbits, shared by all subjects.
    orbit = 3.5
    ts = collect(tr)                              # column: frames x targets
    angles = (2pi .* (0:ntargets - 1) ./ ntargets)'
    tx = orbit .* cos.(2pi * 0.15 .* ts .+ angles)
    ty = 0.55 * orbit .* sin.(2pi * 0.15 .* ts .+ angles)

    # Pursuit dynamics: a critically damped spring on the position, with noise
    # injected into the velocity rather than the position,
    #   dv = (-omega^2 (x - target) - 2 omega v) dt + sigma_v sqrt(dt) dW
    #   dx = v dt
    # Noise on the velocity makes the position once differentiable, so a short
    # segment has a definite heading. White noise on the position instead
    # (first-order OU) turns the heading by tens of degrees between samples:
    # continuous but not smooth, and it renders as a scribble. omega = 10 rad/s
    # is a pursuit response time of about 0.1 s.
    kspring = 100.0     # omega^2
    gamma = 20.0        # 2 omega
    sigma_v = 8.0

    A = zeros(Float32, nx, ny, nt)
    fx = Float64[]
    fy = Float64[]
    ft = Float64[]
    fs = Int[]

    for subj in 1:nsubjects
        # Subjects start on different targets and switch on staggered schedules,
        # so the pooled density covers the same region while the paths differ.
        tgt = mod1(subj, ntargets)
        px = tx[1, tgt] + 0.3 * randn(rng)
        py = ty[1, tgt] + 0.3 * randn(rng)
        vx = 0.0
        vy = 0.0

        for k in 1:nt
            if k > 1 && mod(k + 7 * (subj - 1), dwell_frames) == 0
                tgt = mod1(tgt + rand(rng, 1:(ntargets - 1)), ntargets)
            end

            noise = sigma_v * sqrt(dt)
            vx += (-kspring * (px - tx[k, tgt]) - gamma * vx) * dt + noise * randn(rng)
            vy += (-kspring * (py - ty[k, tgt]) - gamma * vy) * dt + noise * randn(rng)
            px += vx * dt
            py += vy * dt

            stationary_gauss!(view(A, :, :, k), px, py, xr, yr, 0.55, 0.55)

            push!(fx, px)
            push!(fy, py)
            push!(ft, tr[k])
            push!(fs, subj)
        end
    end

    A ./= sum(A) * step(xr) * step(yr) * step(tr)
    return A, xr, yr, tr, (x = fx, y = fy, t = ft, subject = fs)
end

# --- preprocessing ----------------------------------------------------------

# Crop both spatial axes to the cells carrying a non-negligible share of the
# marginal mass, plus `pad` degrees.
function crop_occupied(A, xr, yr; frac = CROP_FRAC, pad = CROP_PAD)
    keep(m) = findall(x -> x >= frac * maximum(m), m)
    ix = keep(vec(sum(A, dims = (2, 3))))
    iy = keep(vec(sum(A, dims = (1, 3))))
    (isempty(ix) || isempty(iy)) && return A, xr, yr

    npad(r) = max(1, round(Int, pad / abs(cellsize(r))))
    i1 = max(first(ix) - npad(xr), 1)
    i2 = min(last(ix) + npad(xr), length(xr))
    j1 = max(first(iy) - npad(yr), 1)
    j2 = min(last(iy) + npad(yr), length(yr))
    return A[i1:i2, j1:j2, :], xr[i1:i2], yr[j1:j2]
end

# Block-average the spatial axes by `s` and coarsen the axes to block centers.
# The tensor is a density per unit area, so averaging rather than subsampling
# keeps the values on the same scale: the integral is preserved because the cell
# area grows by s^2. `fld` truncates, so up to s - 1 cells are dropped per axis.
function decimate_spatial(A, xr, yr; s = SPATIAL_STRIDE)
    s <= 1 && return A, xr, yr

    nx, ny, nt = size(A)
    nxd = fld(nx, s)
    nyd = fld(ny, s)
    # Julia is column-major, so a contiguous block of `s` samples along an axis
    # is obtained by reshapes that put the within-block offset first:
    #   index = (block - 1) * s + offset
    # The within-block axes are therefore 1 and 3, and they are the ones summed.
    # Reshaping to (nxd, s, nyd, s, nt) instead would pair sample i with the
    # block floor(i / nxd) -- a stride-nxd comb, not a block -- and the averaged
    # values would be assigned to the wrong positions, which scrambles the
    # density relative to the axes and to the gaze.
    blocks = reshape(A[1:nxd * s, 1:nyd * s, :], s, nxd, s, nyd, nt)
    B = dropdims(sum(blocks, dims = (1, 3)) ./ (s * s), dims = (1, 3))

    center(r, i) = mean(@view r[(i - 1) * s + 1:i * s])
    xc = [center(xr, i) for i in 1:nxd]
    yc = [center(yr, j) for j in 1:nyd]
    return B, xc, yc
end

# --- cell values and colours ------------------------------------------------

const INFERNO = to_colormap(:inferno)

# Colour of a value normalised to [0, 1]. Sampled here rather than through a
# plot colormap because `meshscatter` takes a vector of colours, one per marker,
# which is what carries alpha per cell.
function ramp_rgb(u)
    n = length(INFERNO)
    c = INFERNO[1 + clamp(round(Int, u * (n - 1)), 0, n - 1)]
    # ColorTypes field access: `red`/`green`/`blue` are Colors accessors and are
    # not exported by Makie.
    return RGBf(c.r, c.g, c.b)
end

# log10 tensor and the colour range of its upper quantiles.
function logscale(A)
    L = log10.(A .+ 0.01f0 * maximum(A))
    lo, hi = quantile(vec(L), LOG_QUANTILES)
    return L, lo, hi
end

# One (x, y) layer normalised to [0, 1], NaN where the cell is at or below the
# threshold. A finite 0 would be drawn as a cube at the bottom of the colour
# range, which is what produces a dark mass filling the box.
u_layer(layer, thr, lo, hi) = ifelse.(layer .> thr, (layer .- lo) ./ (hi - lo), NaN32)

# Occupied cells of a normalised layer as (i, j, colour) triples.
function layer_cells(u)
    out = Tuple{Int, Int, RGBf}[]
    for j in axes(u, 2), i in axes(u, 1)
        v = u[i, j]
        isfinite(v) && push!(out, (i, j, ramp_rgb(v)))
    end
    return out
end

# Positions and colours of one drawn column of cells.
function voxel_cloud(cells, xr, yr, zc, alpha)
    n = length(cells)
    P = Vector{Point3f}(undef, n)
    C = Vector{RGBAf}(undef, n)
    for (m, (i, j, rgb)) in enumerate(cells)
        P[m] = Point3f(xr[i], yr[j], zc)
        C[m] = RGBAf(rgb.r, rgb.g, rgb.b, alpha)
    end
    return P, C
end

# Pool the frames into columns of TPOOL, keeping the per-cell maximum. Column c
# spans frames (c-1)*TPOOL+1 : c*TPOOL and is placed at the window's midpoint
# time. Returns the normalised values, the column times, the per-column cell
# lists (fixed in time, so built once) and the threshold.
function pool_frames(L, tr, lo, hi; thr = quantile(vec(L), VOX_TAIL))
    nt = size(L, 3)
    nb = cld(nt, TPOOL)
    zwin = zeros(Float64, nb)
    cols = Vector{Vector{Tuple{Int, Int, RGBf}}}(undef, nb)

    for c in 1:nb
        k1 = (c - 1) * TPOOL + 1
        k2 = min(c * TPOOL, nt)
        zwin[c] = (tr[k1] + tr[k2]) / 2
        m = dropdims(maximum(@view(L[:, :, k1:k2]), dims = 3), dims = 3)
        cols[c] = layer_cells(u_layer(m, thr, lo, hi))
    end

    return (; zwin, cols, thr, nb)
end

# --- gaze -------------------------------------------------------------------

# Sample indices of each subject, in time order. Each list is sorted by
# construction, so truncating at the current frame is a binary search on it.
function by_subject(gaze)
    subj = hasproperty(gaze, :subject) ? collect(Int, gaze.subject) :
           ones(Int, length(gaze.t))
    nsubj = maximum(subj; init = 1)
    idx = [Int[] for _ in 1:nsubj]
    for n in sortperm(gaze.t)
        push!(idx[subj[n]], n)
    end
    return idx
end

# --- scene builders ---------------------------------------------------------

# Cubes for the tensor up to the current frame. Cells are fixed in time and are
# built once; only the positions and alphas of the drawn prefix are rebuilt per
# step, which is what keeps a slider step cheap.
function voxels!(ax, L, lo, hi, xr, yr, tr, g, tsl)
    pool = pool_frames(L, tr, lo, hi)
    nt = size(L, 3)

    # One marker geometry, pre-scaled in data units. Every cell has the same
    # size, so the non-uniform scaling belongs in the marker and `markersize`
    # stays 1. With `aspect = g.aspect` this box renders as a cube.
    edge = Vec3f(
        g.dx * (1 - VOX_GAP),
        g.dy * (1 - VOX_GAP),
        g.dtc * (1 - VOX_GAP),
    )
    # meshscatter places the marker's own origin at the position, so the box is
    # centerd on the cell: min corner at -edge/2.
    box = Rect3f(Point3f(-0.5f0 .* edge), edge)

    # Two cube plots, one for the pooled past and one for the exact head frame:
    # a per-cell alpha is available within `meshscatter`, but a plot is one
    # artist, so the head's own alpha needs its own plot.
    function cube_plot!()
        pos = Observable(Point3f[])
        col = Observable(RGBAf[])
        meshscatter!(ax, pos;
            marker = box, markersize = 1.0, color = col,
            transparency = true, shading = NoShading)
        return pos, col
    end

    voxpos, voxcol = cube_plot!()
    headpos, headcol = cube_plot!()

    function setvox!(k)
        kk = clamp(cld(k, TPOOL), 1, pool.nb)
        P = Point3f[]
        C = RGBAf[]
        for c in 1:kk
            # 0 at the oldest drawn column, 1 at the one nearest the head
            rel = kk <= 1 ? 1.0 : (c - 1) / (kk - 1)
            alpha = A_OLD + (A_NEW - A_OLD) * rel^1.5
            p, col = voxel_cloud(pool.cols[c], xr, yr, pool.zwin[c], alpha)
            append!(P, p)
            append!(C, col)
        end
        voxpos[] = P
        voxcol[] = C

        # The head is taken from the exact frame rather than from its pooled
        # column, so the slider resolves every frame even though the past
        # advances in TPOOL steps.
        headpos[], headcol[] = voxel_cloud(
            layer_cells(u_layer(@view(L[:, :, k]), pool.thr, lo, hi)),
            xr, yr, Float64(tr[k]), A_HEAD)
        return nothing
    end

    on(tsl) do v
        setvox!(clamp(round(Int, v), 1, nt))
    end
    setvox!(clamp(round(Int, tsl[]), 1, nt))
    return nothing
end

# One polyline per subject. A subject's gaze is continuous between samples, so a
# path is the natural primitive; subjects are not connected to one another,
# since each is a separate walk through the same scene.
function trajectories!(ax, gaze, sidx, tr, tspan, idx)
    for s in eachindex(sidx)
        sel = sidx[s]
        gx, gy, gt = gaze.x[sel], gaze.y[sel], gaze.t[sel]
        base = subject_color(s)

        # Samples after the current frame are absent from the path, not
        # transparent: a transparent segment still writes depth.
        n = @lift searchsortedlast(gt, Float64(tr[$idx]))
        pos = @lift Point3f.(gx[1:$n], gy[1:$n], gt[1:$n])
        col = @lift [RGBAf(base.r, base.g, base.b,
                           trajectory_alpha((tr[$idx] - gt[k]) / tspan))
                     for k in 1:$n]
        lines!(ax, pos; color = col, linewidth = 2.5)
    end
    return nothing
end

# The current (x, y) slice, with the fixations inside a window around it. Points
# and not paths here: the window is 0.24 s long, so continuity is not the
# question and a marker per fixation is easier to count.
function slice!(ax, L, xr, yr, lo, hi, gaze, sidx, tr, idx; dtwin = 0.12)
    sl = @lift L[:, :, $idx]
    heatmap!(ax, xr, yr, sl; colormap = :inferno, colorrange = (lo, hi))
    limits!(ax, extrema(xr)..., extrema(yr)...)

    for s in eachindex(sidx)
        sel = sidx[s]
        near = @lift filter(k -> abs(gaze.t[k] - tr[$idx]) <= dtwin, sel)
        scatter!(ax, @lift(gaze.x[$near]), @lift(gaze.y[$near]);
            color = subject_color(s), markersize = 11, marker = :circle,
            strokecolor = RGBf(0.08, 0.08, 0.08), strokewidth = 1.2)
    end
    return nothing
end

# Time slider, play/pause, readout and arrow-key stepping. Returns the frame
# index as an Observable{Int}.
function time_controls!(fig, tr)
    nt = length(tr)
    ctrl = GridLayout()
    fig[3, 1:2] = ctrl

    # `$tis.value` would splice the Slider rather than its Observable, so bind
    # the observable to a local and splice that.
    tis = Slider(fig[2, 1:2], range = 1:nt, startvalue = 1, tellwidth = false)
    tsl = tis.value
    idx = @lift clamp(round(Int, $tsl), 1, nt)

    playing = Observable(false)
    play = Button(ctrl[1, 1], label = "play", tellwidth = false)
    Label(ctrl[1, 2],
        @lift("t = " * string(round(tr[$idx], digits = 3)) *
              " s    frame " * string($idx) * " / " * string(nt)),
        tellwidth = false, halign = :left)

    on(play.clicks) do _
        playing[] = !playing[]
        play.label = playing[] ? "pause" : "play"
    end

    on(playing) do running
        running || return nothing
        @async while playing[]
            tis.value = tis.value >= nt ? 1.0 : tis.value + 1
            sleep(1 / 24)
            yield()
        end
    end

    on(events(fig).keyboardbutton) do e
        e.action == Keyboard.press || return nothing
        if e.key == Keyboard.right
            tis.value = min(Float64(nt), tis.value + 1)
        elseif e.key == Keyboard.left
            tis.value = max(1.0, tis.value - 1)
        end
        return nothing
    end

    return tis, tsl, idx
end

# --- viewer -----------------------------------------------------------------

"""
    explore(A, xr, yr, tr, gaze) -> Figure, Slider

Draw the tensor and the gaze. `gaze` is a named tuple `(x, y, t[, subject])`.
"""
function explore(A, xr, yr, tr, gaze)
    A, xr, yr = crop_occupied(A, xr, yr)
    A, xr, yr = decimate_spatial(A, xr, yr)

    g = cube_geometry(xr, yr, tr, gaze)
    L, lo, hi = logscale(A)
    sidx = by_subject(gaze)

    fig = Figure(size = (1500, 860), backgroundcolor = RGBf(0.09, 0.09, 0.11))

    ax3 = Axis3(fig[1, 1],
        xlabel = "x (deg)", ylabel = "y (deg)", zlabel = "t (s)",
        aspect = g.aspect, perspectiveness = 0.35,
        title = "p(x, y, t), grown to the current frame")
    limits!(ax3, g.xlim..., g.ylim..., g.zlim...)

    ax2 = Axis(fig[1, 2],
        xlabel = "x (deg)", ylabel = "y (deg)",
        aspect = DataAspect(), title = "current slice")

    tis, tsl, idx = time_controls!(fig, tr)
    voxels!(ax3, L, lo, hi, xr, yr, tr, g, tsl)
    trajectories!(ax3, gaze, sidx, tr, g.tspan, idx)
    slice!(ax2, L, xr, yr, lo, hi, gaze, sidx, tr, idx)

    return fig, tis
end

# --- run --------------------------------------------------------------------
function main()
    A, xr, yr, tr, gaze = demo_data()
    fig, _ = explore(A, xr, yr, tr, gaze)
    screen = display(fig)
    # if the window closes as soon as it opens, replace this with readline()
    wait(screen)
    return nothing
end

# To write a video of the growth instead of opening a window:
#
#   GLMakie.activate!(visible = false)
#   A, xr, yr, tr, gaze = demo_data()
#   fig, tis = explore(A, xr, yr, tr, gaze)
#   record(fig, "/rool-drive/data/mot/gaze tensor growth.mp4", 1:length(tr);
#       framerate = 30) do i
#       tis.value = i
#   end

main()
