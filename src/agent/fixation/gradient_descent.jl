export FixationProtocol, GDFixation

"""
    $(TYPEDEF)

Parameters for gradient optimized gaze.

The controller minimises, over the fixation `f`,

    L(f) = -Σ_i w_i * exp(-(||x_i - f|| / σ)^1.5)                     coverage
         + ½ λ_l2  * ||f - f_prev||²                                  l2
         + ½ λ_s   * ||f - f_prev - v_prev||²                         smoothness

by fixed-length heavy-ball iterations from the current fixation. The coverage
term rewards a fixation that sits on the task-relevance mass passed in by the
attention module. The two movement terms are springs anchored at the previous
fixation and at the previous fixation extrapolated along the last saccade; they
dampen jumps to the coverage optimum. The committed saccade is gated on the
improvement in the coverage term alone.

---

$(TYPEDFIELDS)
"""
@kwdef struct GDFixation <: FixationProtocol
    """Minimum improvement in the coverage loss for a proposed saccade to be
    committed, in loss units (dimensionless relevance mass). A proposal whose
    gain `L_cov(f_t) - L_cov(f_prop)` does not exceed this leaves the fixation
    and `fixation_vel` unchanged, so the controller holds still. The movement
    terms do not enter this test."""
    eta_saccade::Float64 = 0.05
    """Learning rate of the gradient step, in px per unit gradient. Multiplies
    the summed gradient before the momentum buffer is updated."""
    lr::Float64 = 1.0
    """Heavy-ball coefficient of the momentum buffer, in [0, 1). The buffer is
    updated as `b <- momentum * b + lr * ∇L` and subtracted from the fixation,
    so values near 1 carry velocity across many iterations within a tick. It
    is not a temporal term: the buffer is reset to zero at the start of each
    call to `opt_fix!`."""
    momentum::Float64 = 0.9
    """Fixed iteration count of the descent loop. No tolerance or convergence
    test is applied; the loop always runs to completion, and the final iterate
    (clamped to `bounds`) is the proposal."""
    num_steps::Int64 = 100
    """Lower and upper corners of the box the fixation is clamped to after
    every iteration, in arena pixels."""
    bounds::Tuple{S2V, S2V} = (S2V(-400.0, -400.0), S2V(400.0, 400.0))
    """Unused. Retained in the parameter set but read by no code path; it was
    intended as a temperature on the task-relevance weights before they reach
    the coverage term."""
    tau_importance::Float64 = 1.0
    """Width of the coverage kernel in pixels. Sets the spatial extent over
    which each support point attracts the fixation: a target at distance
    `σ` contributes `exp(-1) ≈ 0.37` of its weight, and beyond roughly `3σ`
    the contribution is below `10⁻⁴`. Small values give a nearly local
    fixation that ignores distant objects; large values let a single fixation
    integrate the whole map."""
    sigma_fovea::Float64 = 50.0
    """Unused. Read by no code path; the momentum buffer uses `momentum`
    instead. Any value here has no effect on the trajectory."""
    gamma::Float64 = 0.9
    """Weight of the penalty pulling the fixation toward the previous
    fixation, `½ λ_l2 * ||f - f_prev||²`. With `lambda_smooth` it forms a
    single spring: the two penalties are jointly a pull toward
    `f_prev + λ_s/(λ_l2 + λ_s) * v_prev`, i.e. a constant-velocity
    extrapolation with the restoring strength `λ_l2 + λ_s`."""
    lambda_l2::Float64 = 0.0001
    """Weight of the penalty pulling the fixation toward the previous
    fixation extrapolated along the last saccade,
    `½ λ_s * ||f - f_prev - v_prev||²`. Larger values make the controller
    second-order in time: it continues the previous saccade direction unless
    the coverage term opposes it, and it damps reversals. `v_prev` is zero
    after a rejected saccade, in which case this term coincides with the l2
    term."""
    lambda_smooth::Float64 = 0.0005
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
    """Loss at the current fixation
    The coverage term alone, `-Σ w_i * exp(-(||x_i - f_t|| / σ)^1.5)`,
    evaluated at `fixation` before iterating. Negative, since it is the
    negative of a sum of non-negative kernels; the movement penalties are not
    included."""
    loss::Float64
    """Proposed gain in loss (init_loss - final_loss)
    Coverage-term improvement of the proposal, `loss - L_cov(proposal)`, i.e.
    the quantity compared against `eta_saccade`. Positive whenever the
    proposal raises the coverage mass under the fixation. Because it excludes
    the movement penalties, a proposal can carry a large positive gain while
    the optimiser was merely coasting along `fixation_vel`."""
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
    foveal_loss_and_grad!(grad, fixation, targets, weights) -> Float64

Weighted absolute-distance loss and its gradient with respect to the fixation:

    dL/df = sum_i w_i * (f - x_i) / ||x_i - f||

The summand is undefined at `x_i == f`; that case is skipped, which selects one
element of the subdifferential, so `grad` is a valid descent direction but not
the unique gradient there. Intended for logging and for the saccade diagnostic;
the minimiser comes from `weiszfeld_fixation`.
"""
function foveal_loss_and_grad!(grad::MVector{2, Float32},
                               fixation::SVector{2, Float32},
                               targets::AbstractVector{S2V},
                               weights::AbstractVector{Float64})
    gx = 0.0
    gy = 0.0
    loss = 0.0
    @inbounds for i in 1:length(targets)
        w = weights[i]
        if w <= 0
            continue
        end
        dx = Float64(fixation[1]) - Float64(targets[i][1])
        dy = Float64(fixation[2]) - Float64(targets[i][2])
        d = sqrt(dx * dx + dy * dy)
        loss += w * d
        if d < 1.0e-12
            continue
        end
        gx += w * dx / d
        gy += w * dy / d
    end
    grad[1] += Float32(gx)
    grad[2] += Float32(gy)

    return loss
end

function move_loss_and_grad!(grad::MVector{2, Float32},
                             f_curr::SVector{2, Float32},
                             f_prev::SVector{2, Float32},
                             v_prev::SVector{2, Float32},
                             l2::Float32,
                             smooth::Float32)
    disp = f_curr - f_prev

    # L_l2 = 0.5 * l2 * ||f - f_prev||^2
    #     => ∇ = l2 * (f - f_prev)
    displacement_loss =
        0.5 * l2 * norm(disp)

    # L_smooth = 0.5 * smooth * ||f - f_prev - v_prev||^2
    #     => ∇ = smooth * (f - f_prev - v_prev)
    jitter_loss =
        0.5 * smooth * norm(disp - v_prev)

    loss = displacement_loss + jitter_loss

    dx, dy = l2 * disp + smooth * (disp - v_prev)
    grad[1] += dx
    grad[2] += dy

    return loss
end

"""
    opt_fix!(fstate, fprot, amap, weights)

Performs 2D momentum gradient descent to resolve next fixation coordinates.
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

    # Gaze gradients (dx, dy)
    gaze_grad = MVector{2, Float32}(0.0f0, 0.0f0)
    momentum_buf = MVector{2, Float32}(0.0f0, 0.0f0)

    # casting optimization parameters
    # TODO: remove? 
    sigma_f = Float32(fprot.sigma_fovea)
    lr = Float32(fprot.lr)
    mom = Float32(fprot.momentum)
    l2 = Float32(fprot.lambda_l2)
    smooth = Float32(fprot.lambda_smooth)

    # Scene bounds (to clamp gaze)
    min_b = SVector{2, Float32}(fprot.bounds[1][1], fprot.bounds[1][2])
    max_b = SVector{2, Float32}(fprot.bounds[2][1], fprot.bounds[2][2])

    # Initial loss at f_t (assumes 0 motor loss)
    init_cov_loss = cur_cov_loss =
        foveal_loss_and_grad!(gaze_grad, f_prev, amap, weights)

    # Momentum gradient descent
    for _ in 1:fprot.num_steps
        # Loss and gradients
        fill!(gaze_grad, 0f0)
        cur_cov_loss = foveal_loss_and_grad!(gaze_grad, f_curr, amap, weights)
        cur_mov_loss =
            move_loss_and_grad!(gaze_grad, f_curr, f_prev, v_prev, l2, smooth)
        cur_loss = cur_cov_loss + cur_mov_loss
        
        # Momentum
        momentum_buf = mom * momentum_buf + lr * gaze_grad
        f_curr = clamp.(f_curr - momentum_buf, min_b, max_b)
    end

    # Loss at the state that would actually be committed. `final_loss` from the
    # loop lags one update behind `f_curr`.
    cur_cov_loss = foveal_loss_and_grad!(gaze_grad, f_curr, amap, weights)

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
