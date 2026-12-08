export FixationProtocol, GDFixation, coverage_density, log_coverage_density,
       coverage_log_loss

"""
    $(TYPEDEF)

Parameters for gradient optimized gaze.

The controller maximises, over the fixation `f`, the single objective

    J(f) = log p(f) - M(f) / σ²                                        (1)
    p(f) = Σ_i w_i exp(-||x_i - f||² / (2 σ²))                         coverage
    M(f) = ½ λ_l2 ||f - f_prev||²                                      l2
         + ½ λ_s  ||f - f_prev - v_prev||²                             smoothness

by gradient ascent with step `σ²`,

    f <- f + σ² ∇J = f + [m(f) - f] - [λ_l2 (f - f_prev)
                                     + λ_s (f - f_prev - v_prev)],     (2)

where `m(f) = Σ_i w_i K_i x_i / Σ_i w_i K_i` is the closed-form mean of the
Gaussian mixture. The coverage step `m(f) - f` equals `σ² ∇log p` exactly, so it
needs no learning rate: a Gaussian is the kernel for which the ascent step is
available in closed form. Dividing `M` by `σ²` in (1) makes the motor gradient in
(2) un-scaled, so `λ_l2` and `λ_s` are in world units per iteration.

The three oculomotor behaviours follow from (2) without additional machinery.
At a mode, `m(f) = f` and the coverage step vanishes, which is fixation. When a
mode translates, `m(f)` trails it by `λ_l2` times the object displacement per
iteration, which is pursuit with a lag set by the motor cost. When relevance
moves to another object, `m(f)` jumps because the mixture mass has moved, so the
fixation crosses the field in a few iterations, which is a saccade. The
coverage step is a full jump toward the current mixture mean rather than a
scaled gradient, so it does not vanish at the mode of a competing object; this
is what lets relevance transfer between objects without a selection rule.

Two properties follow from (2) and are worth keeping in view. First, with
`f_prev` held fixed over a tick, the iteration on a single target is
`f <- x - λ (f - f_prev)` with `λ = λ_l2 + λ_s`, stable for `λ < 2` and
oscillating for `1 < λ < 2`. Second, the terminal position is short of the
target by about `λ_l2 ||f - f_prev||`, so a large `λ_l2` trades a visible
undershoot for a strong motor penalty.

The committed saccade is gated on the improvement in the coverage term alone,
`log p(f_new) - log p(f_prev)`.

---

$(TYPEDFIELDS)
"""
@kwdef struct GDFixation <: FixationProtocol
    """Minimum improvement in the coverage term for a proposed saccade to be
    committed, in nats (natural-log units of relevance density). A proposal
    whose gain `log p(f_prop) - log p(f_t)` does not exceed this leaves the
    fixation and `fixation_vel` unchanged, so the controller holds still. The
    movement penalties do not enter this test. Since `p <= Σ w_i = 1`, gains are
    bounded above by `-log p(f_t)`; small values (10⁻³ to 10⁻²) reject noise
    without rejecting genuine transfers of relevance."""
    eta_saccade::Float64 = 1.0e-3
    """Multiplier on the coverage jump `m(f) - f` in (2). At `1` the jump is the
    exact ascent step for the Gaussian coverage term and is left at 1 unless the
    trajectory is deliberately slowed, which is what the movement penalties are
    for. Values above 1 overshoot the mixture mean."""
    lr::Float64 = 1.0
    """Unused. Read by no code path. The heavy-ball buffer was removed when the
    update became the closed-form ascent of (2): the coverage step is already a
    full jump to the mixture mean, and accumulating it in a buffer overshoots
    the mode. The temporal smoothing that momentum provided is the job of
    `lambda_smooth`."""
    momentum::Float64 = 0.9
    """Maximum iteration count of the ascent loop. The loop stops early when an
    iterate moves by less than `1e-4` world units in both coordinates, so on a
    converged mode it typically uses two or three iterations. The final iterate
    (clamped to `bounds`) is the proposal."""
    num_steps::Int64 = 100
    """Lower and upper corners of the box the fixation is clamped to after
    every iteration, in arena pixels."""
    bounds::Tuple{S2V, S2V} = (S2V(-400.0, -400.0), S2V(400.0, 400.0))
    """Unused. Retained in the parameter set but read by no code path; it was
    intended as a temperature on the task-relevance weights before they reach
    the coverage term."""
    tau_importance::Float64 = 1.0
    """Width of the coverage kernel, in arena units (degrees in the notebooks).
    Sets the spatial extent over which each support point attracts the fixation:
    a target at distance `σ` contributes `exp(-1) ≈ 0.37` of its weight, and
    beyond roughly `3σ` below `10⁻⁴`. This is also the ascent step length `σ²`
    of (2), so it sets the speed of a saccade as well as its tolerance. Two
    constraints set its scale: `σ` must be less than about half the arena or the
    mixture is unimodal and every fixation lands at the array centroid, and it
    must exceed roughly a third of the typical object spacing or a fixation
    cannot leave the well of the object it occupies — relevance transfer is
    bounded by `exp(-(D/σ)²/2)` against the local mode's curvature. For objects
    spaced ~35° in a 60° arena, `σ = 16` transfers correctly and lands within
    ~1° of the target at `λ_l2 = 1e-2`."""
    sigma_fovea::Float64 = 16.0
    """Unused. Read by no code path. Any value here has no effect on the
    trajectory."""
    gamma::Float64 = 0.9
    """Weight of the penalty pulling the fixation toward the previous
    fixation, `½ λ_l2 * ||f - f_prev||²`. With `lambda_smooth` it forms a single
    spring of strength `λ_l2 + λ_s` anchored at
    `f_prev + λ_s/(λ_l2 + λ_s) v_prev`. Because the spring opposes the whole
    displacement accumulated within a tick, `λ_l2` is also the pursuit lag in
    world units per unit of object displacement per tick, and it produces a
    steady-state undershoot of about `λ_l2 ||f - f_prev||`. Total spring weight
    above 1 makes the iteration oscillate and above 2 diverge."""
    lambda_l2::Float64 = 0.01
    """Weight of the penalty pulling the fixation toward the previous fixation
    extrapolated along the last saccade, `½ λ_s * ||f - f_prev - v_prev||²`.
    Larger values make the controller second-order in time: it continues the
    previous saccade direction unless the coverage term opposes it, and it damps
    reversals. `v_prev` is zero after a rejected saccade, in which case this term
    coincides with the l2 term. Keep `λ_l2 + λ_s < 1` for a non-oscillatory
    approach and below 2 for stability."""
    lambda_smooth::Float64 = 0.001
end

"""
    $(TYPEDEF)

Stores allocations for gaze control.

Mutable state of the fixation controller, advanced in place by `opt_fix!` once
per tick. The optimiser runs to a fixed iteration count inside a single call,
so `fixation` changes at most by one saccade per tick; the remaining fields
describe the proposal that was scored. All fields except
`targets` and `weights` are `Float32` to match the arithmetic of the descent
loop; `targets` is `Float64` because it aliases the attention map's coordinates
(`S2V = SVector{2, Float64}`) and is converted per outer loop.

`proposal`, `loss`, `gain`, `targets` and `weights` are written on every call,
before the saccade gate, so after a rejected saccade they describe a proposal
that was *not* committed. They are diagnostics of the last optimisation, not
necessarily of the current fixation.

---

$(TYPEDFIELDS)
"""
mutable struct GDFixationState <: MentalState{GDFixation}
    """Current gaze position in arena pixels, e.g., `(-400, 400)²`. Read as the
    starting point of each optimisation and overwritten by the proposal only
    when the saccade gate accepts, so it lags `proposal` after a rejection."""
    fixation::MVector{2, Float32}
    """Committed saccade vector from the previous tick, in px:
    `fixation_new - fixation_old`. Zeroed when a saccade is rejected. Enters
    the optimiser as the constant-velocity anchor `f_prev + v_prev` of the
    smoothness penalty, so at zero this term reduces to the l2 penalty."""
    fixation_vel::MVector{2, Float32}
    """Task-relevance support of the last fixation step (object positions).
    Copy of the attention map's support points, in arena pixels. Replaced
    wholesale on every call, before the gate."""
    targets::Vector{S2V}
    """Task-relevance mass at each target (sums to 1).
    Copy of the attention weights, aligned with `targets`. Entries at or below
    zero are skipped by both the loss and the gradient, so a target with no
    mass contributes nothing to either."""
    weights::Vector{Float64}
    """Fixation the optimiser would commit to next.
    The clamped final iterate of the descent loop, recorded before the gate.
    Differs from `fixation` by the proposed saccade `proposal - fixation` when
    the gate accepts, and is the rejected candidate when it does not."""
    proposal::MVector{2, Float32}
    """Coverage log-loss at the current fixation, in nats.
    `-log p(f_t)` with `p` the Gaussian mixture of (1), evaluated at `fixation`
    before iterating. Non-negative, and zero when a single support point carries
    the whole weight and the fixation sits on it; the movement penalties are not
    included."""
    loss::Float64
    """Proposed gain in coverage log-loss (`loss - coverage at proposal`)
    `log p(proposal) - log p(fixation)`, the quantity compared against
    `eta_saccade`. Positive whenever the proposal raises the coverage density
    under the fixation, and bounded above by `-log p(fixation)`. Because it
    excludes the movement penalties, a proposal can carry a positive gain while
    the optimiser merely continued the previous saccade."""
    gain::Float64
end

function GDFixationState()
    return GDFixationState(MVector{2, Float32}(0.0f0, 0.0f0),
                           MVector{2, Float32}(0.0f0, 0.0f0),
                           S2V[],
                           Float64[],
                           MVector{2, Float32}(0.0f0, 0.0f0),
                           0.0,
                           0.0)
end
MentalModule(p::GDFixation) = MentalModule(p, GDFixationState())

function step_module!(f::MentalModule{F}, t::Int64, v::MentalModule{V}, a::MentalModule{A}
                      ) where {F<:GDFixation, V<:PFPerception, A<:AdaptiveComputation}
    # Check if attention map is ready
    isready(a) || return nothing
    amap, weights = attention_map(a, v)

    # 1. Gradient descent on gaze coordinates
    fprot, fstate = mparse(f)
    opt_fix!(fstate, fprot, amap, weights)
    return nothing
end

function get_fixation(f::MentalModule{<:GDFixation})
    _, s = mparse(f)
    S2V(s.fixation)
end




"""
    coverage_density(targets, weights, sigma, x, y) -> Float64

`p(f) = Σ_i w_i exp(-||x_i - f||² / (2 σ²))` at `f = (x, y)`, the coverage
term of the fixation objective. Units are the reciprocal of arena area times
weight, so `p <= Σ w_i = 1`. Targets with `w_i <= 0` are skipped. Returns `0.0`
when no weight is positive.
"""
function coverage_density(targets::AbstractVector{S2V},
                          weights::AbstractVector{Float64},
                          sigma::Float64,
                          x::Float64,
                          y::Float64)
    two_var = 2.0 * sigma * sigma
    inv_two_var = 1.0 / two_var
    p = 0.0
    @inbounds for i in eachindex(targets)
        w = weights[i]
        if w <= 0
            continue
        end
        dx = Float64(targets[i][1]) - x
        dy = Float64(targets[i][2]) - y
        p += w * exp(-(dx * dx + dy * dy) * inv_two_var)
    end
    return p
end

"""
    log_coverage_density(targets, weights, sigma, x, y) -> Float64

`log p(f)` at `f = (x, y)`, the coverage term of `J` in (1). Its gradient in `f`
is `(m(f) - f) / σ²` with `m` the mixture mean, so gradient ascent on this term
with step `σ²` is the exact step `m(f) - f` of equation (2). Returns `-Inf` when
no kernel mass is present, which keeps the ascent step at zero there.
"""
function log_coverage_density(targets::AbstractVector{S2V},
                              weights::AbstractVector{Float64},
                              sigma::Float64,
                              x::Float64,
                              y::Float64)
    p = coverage_density(targets, weights, sigma, x, y)
    if p <= 0.0
        return -Inf
    end

    return log(p)
end

"""
    coverage_log_loss(targets, weights, sigma, x, y) -> Float64

`-log p(f)` at `f = (x, y)`: the coverage term of `J` with the sign flipped, so
that lower is better. In nats; equal to 0 at a support point that carries the
whole weight, and returned as `Inf` when no kernel mass is present. This is the
quantity the saccade gate thresholds and the visualiser reports; it is
`-log_coverage_density`.
"""
function coverage_log_loss(targets::AbstractVector{S2V},
                           weights::AbstractVector{Float64},
                           sigma::Float64,
                           x::Float64,
                           y::Float64)
    return -log_coverage_density(targets, weights, sigma, x, y)
end

"""
    mixture_mean(targets, weights, sigma, f) -> SVector{2, Float64}

`m(f) = Σ_i w_i K_i x_i / Σ_i w_i K_i`, the mean of the mixture weights at `f`.
Returns `f` when no weight is positive, which leaves the ascent step at zero.
"""
function mixture_mean(targets::AbstractVector{S2V},
                      weights::AbstractVector{Float64},
                      sigma::Float64,
                      f::SVector{2, Float32})
    two_var = 2.0 * sigma * sigma
    inv_two_var = 1.0 / two_var
    sw = 0.0
    mx = 0.0
    my = 0.0
    @inbounds for i in eachindex(targets)
        w = weights[i]
        if w <= 0
            continue
        end
        dx = Float64(targets[i][1]) - Float64(f[1])
        dy = Float64(targets[i][2]) - Float64(f[2])
        k = w * exp(-(dx * dx + dy * dy) * inv_two_var)
        sw += k
        mx += k * Float64(targets[i][1])
        my += k * Float64(targets[i][2])
    end

    if sw <= 0.0
        return SVector{2, Float64}(Float64(f[1]), Float64(f[2]))
    end

    return SVector{2, Float64}(mx / sw, my / sw)
end

"""
    fixation_ascent_step(targets, weights, sigma, f, f_prev, v_prev, l2, smooth,
                         lr) -> SVector{2, Float32}

One iteration of equation (2): `f + σ² ∇J`, with the coverage gradient
`m(f) - f` evaluated in closed form and the motor gradient subtracted. `lr`
multiplies the coverage jump only and is 1 for the exact ascent step. Every
quantity is in world units per iteration, so `l2` and `smooth` are not scaled by
`sigma`. Returns `f` unchanged when no kernel mass is present.
"""
function fixation_ascent_step(targets::AbstractVector{S2V},
                              weights::AbstractVector{Float64},
                              sigma::Float64,
                              f::SVector{2, Float32},
                              f_prev::SVector{2, Float32},
                              v_prev::SVector{2, Float32},
                              l2::Float32,
                              smooth::Float32,
                              lr::Float32)
    m = mixture_mean(targets, weights, sigma, f)

    # σ² ∇log p, scaled by lr
    gap_x = lr * (m[1] - Float64(f[1]))
    gap_y = lr * (m[2] - Float64(f[2]))

    # ∇M at the current fixation
    disp_x = Float64(f[1]) - Float64(f_prev[1])
    disp_y = Float64(f[2]) - Float64(f_prev[2])
    jit_x = disp_x - Float64(v_prev[1])
    jit_y = disp_y - Float64(v_prev[2])
    motor_x = Float64(l2) * disp_x + Float64(smooth) * jit_x
    motor_y = Float64(l2) * disp_y + Float64(smooth) * jit_y

    return SVector{2, Float32}(Float64(f[1]) + gap_x - motor_x,
                               Float64(f[2]) + gap_y - motor_y)
end

"""
    opt_fix!(fstate, fprot, amap, weights)

Runs the ascent of equation (2) for at most `num_steps` iterations to resolve
the next fixation, then applies the saccade gate.

`f_prev` is fixed at the frame boundary for the whole loop, so the movement
penalties measure displacement from the last committed fixation and the
terminal offset is the steady-state undershoot `λ_l2 ||f - f_prev||`. The loop
stops early when an iterate moves by less than `1e-4` in both coordinates.
"""
function opt_fix!(fstate::GDFixationState,
                  fprot::GDFixation,
                  amap::AbstractVector{S2V},
                  weights::AbstractVector{Float64})
    n = length(amap)
    n == 0 && return nothing

    # Gaze state
    f_prev = f_curr = SVector{2, Float32}(fstate.fixation)
    v_prev = SVector{2, Float32}(fstate.fixation_vel)

    # casting optimization parameters
    sigma_f = Float64(fprot.sigma_fovea)
    lr = Float32(fprot.lr)
    l2 = Float32(fprot.lambda_l2)
    smooth = Float32(fprot.lambda_smooth)

    # Scene bounds (to clamp gaze)
    min_b = SVector{2, Float32}(fprot.bounds[1][1], fprot.bounds[1][2])
    max_b = SVector{2, Float32}(fprot.bounds[2][1], fprot.bounds[2][2])

    # Coverage log-loss at f_t, with the motor penalties zero by construction
    init_cov_loss = coverage_log_loss(amap, weights, sigma_f,
                                      Float64(f_prev[1]), Float64(f_prev[2]))

    # Closed-form gradient ascent
    for _ in 1:fprot.num_steps
        f_next = fixation_ascent_step(amap, weights, sigma_f,
                                      f_curr, f_prev, v_prev, l2, smooth, lr)
        f_next = clamp.(f_next, min_b, max_b)
        if abs(f_next[1] - f_curr[1]) < 1.0f-4 && abs(f_next[2] - f_curr[2]) < 1.0f-4
            f_curr = f_next
            break
        end
        f_curr = f_next
    end

    # Coverage log-loss at the state that would actually be committed.
    cur_cov_loss = coverage_log_loss(amap, weights, sigma_f,
                                     Float64(f_curr[1]), Float64(f_curr[2]))

    # Evaluate saccade gain threshold
    gain = init_cov_loss - cur_cov_loss

    # Record the candidate and its score before the gate, so that a proposed
    # saccade which is rejected can be inspected.
    fstate.proposal[1] = f_curr[1]
    fstate.proposal[2] = f_curr[2]
    fstate.loss = Float64(init_cov_loss)
    fstate.gain = Float64(gain)
    fstate.targets = collect(amap)
    fstate.weights = collect(weights)

    if gain > Float32(fprot.eta_saccade)
        # Commit saccade
        fstate.fixation_vel[1] = f_curr[1] - fstate.fixation[1]
        fstate.fixation_vel[2] = f_curr[2] - fstate.fixation[2]
        fstate.fixation[1] = f_curr[1]
        fstate.fixation[2] = f_curr[2]
    else
        # Fixation holds
        fstate.fixation_vel .= 0.0f0
    end

    return nothing
end
