export FixationProtocol, GDFixation

@kwdef struct GDFixation <: FixationProtocol
    eta_saccade::Float64 = 0.05
    lr::Float64 = 1.0
    momentum::Float64 = 0.9
    num_steps::Int64 = 100
    bounds::Tuple{S2V, S2V} = (S2V(-400.0, -400.0), S2V(400.0, 400.0))
    tau_importance::Float64 = 1.0
    sigma_fovea::Float64 = 50.0
    gamma::Float64 = 0.9
    lambda_l2::Float64 = 0.0001
    lambda_smooth::Float64 = 0.0005
end

mutable struct GDFixationState <: MentalState{GDFixation}
    fixation::MVector{2, Float32}
    fixation_vel::MVector{2, Float32}
    "Task-relevance support of the last fixation step (object positions)"
    targets::Vector{S2V}
    "Task-relevance mass at each target (sums to 1)"
    weights::Vector{Float64}
    "Fixation the optimiser would commit to next"
    proposal::MVector{2, Float32}
    "Loss at the current fixation"
    loss::Float64
    "Proposed gain in loss (init_loss - final_loss)"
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
    l1_loss!(fixation, targets, weights) -> Float64

Weighted absolute-distance loss

    L(f) = sum_i w_i * ||x_i - f||

in pixels. Lower is better: placing the fixation on an object contributes the
distances from every other object. No length scale and no exponential appear,
so an object 240 px away counts for its weight exactly as much as one 40 px
away.
"""
function l1_loss(fixation::SVector{2, Float32},
                 targets::AbstractVector{S2V},
                 weights::AbstractVector{Float64})
    loss = 0.0
    @inbounds for i in 1:length(targets)
        w = weights[i]
        if w <= 0
            continue
        end
        dx = Float64(targets[i][1]) - Float64(fixation[1])
        dy = Float64(targets[i][2]) - Float64(fixation[2])
        loss += w * sqrt(dx * dx + dy * dy)
    end
    return loss
end


"""
    l1_loss_grad!(grad, fixation, targets, weights) -> Float64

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
    grad[1] = Float32(gx)
    grad[2] = Float32(gy)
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

    f_prev = SVector{2, Float32}(fstate.fixation)
    v_prev = SVector{2, Float32}(fstate.fixation_vel)
    f_curr = f_prev
    momentum_buf = MVector{2, Float32}(0.0f0, 0.0f0)
    cov_grad = MVector{2, Float32}(0.0f0, 0.0f0)

    sigma_f = Float32(fprot.sigma_fovea)
    lr = Float32(fprot.lr)
    mom = Float32(fprot.momentum)
    l2 = Float32(fprot.lambda_l2)
    smooth = Float32(fprot.lambda_smooth)

    min_b = SVector{2, Float32}(fprot.bounds[1][1], fprot.bounds[1][2])
    max_b = SVector{2, Float32}(fprot.bounds[2][1], fprot.bounds[2][2])

    # Initial loss at f_t
    init_cov_loss = foveal_loss_and_grad!(cov_grad, f_prev, amap, weights)
    init_loss = init_cov_loss
    final_loss = init_loss

    # 100-step Momentum GD Loop (Stack-only, 0 allocations)
    for _ in 1:fprot.num_steps
        final_loss = foveal_loss_and_grad!(cov_grad, f_curr, amap, weights)
        
        # Movement cost gradients:
        # L_l2 = 0.5 * l2 * ||f - f_prev||^2         => ∇ = l2 * (f - f_prev)
        # L_smooth = 0.5 * smooth * ||f - f_prev - v_prev||^2 => ∇ = smooth * (f - f_prev - v_prev)
        disp = f_curr - f_prev
        move_grad = l2 * disp + smooth * (disp - v_prev)

        # @show cov_grad
        total_grad = cov_grad + move_grad

        momentum_buf = mom * momentum_buf + lr * total_grad
        f_curr = clamp.(f_curr - momentum_buf, min_b, max_b)
    end

    # Loss at the state that would actually be committed. `final_loss` from the
    # loop lags one update behind `f_curr`.
    final_loss = foveal_loss_and_grad!(cov_grad, f_curr, amap, weights)

    # Evaluate saccade gain threshold
    gain = init_loss - final_loss

    # Record the candidate and its score before the gate, so that a proposed
    # saccade which is rejected can be inspected.
    fstate.proposal[1] = f_curr[1]
    fstate.proposal[2] = f_curr[2]
    fstate.loss = Float64(init_loss)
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
