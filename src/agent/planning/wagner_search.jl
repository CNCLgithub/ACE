export WagnerSearch

"""
    ($TYPEDEF)

Protocol for estimating the marginal target probabilities so far.

---

$(TYPEDFIELDS)

"""
struct WagnerSearch <: PlanningProtocol
end

mutable struct WSState <: MentalState{WagnerSearch}
    chain::Vector{LTrace}
    target_weights::Vector{Float64}
    expectation::Float64
    uncertainty::Float64
end

function WSState(p::WagnerSearch)
    WSState(Trace[], Float64[], 0.0, 1.0)
end

function MentalModule(p::WagnerSearch)
    MentalModule(p, WSState(p))
end

# helper to extract planning state
function decision_expectation(pm::MentalModule{T}) where {T<:WagnerSearch}
    _, state = mparse(pm)
    state.expectation
end

function seed_state!(state::WSState, protocol::WagnerSearch,
                     perception::MentalModule{PFPerception})

    vp, vs = mparse(perception)
    traces = sample_unweighted_traces(vs.chain.particles, vp.pf.particles)
    state.chain = traces
    return nothing
end

"""

$(SIGNATURES)

Computes the marginal over collision counts.

Also updates the \$\\delta \\pi\$ records in the attention module.
"""
function step_module!(planner::MentalModule{T},
                      t::Int,
                      perception::MentalModule{V}
                      ) where {T<:WagnerSearch,
                               V<:PerceptionProtocol}
    # Propogate info from perception
    protocol, state = mparse(planner)
    seed_state!(state, protocol, perception)
    # Initial estimate of marginal red-green ratio
    update_expectation!(state, protocol)
    return nothing
end

function update_planning!(m::MentalModule{WagnerSearch},
                          new_trace::LTrace, i::Int)
    _, state = mparse(m)
    state.chain[i] = new_trace
    return nothing
end

function update_expectation!(m::MentalModule{WagnerSearch})
    p, state = mparse(m)
    update_expectation!(state, p)
    return nothing
end

function update_expectation!(state::WSState, p::WagnerSearch)
    expected_reward, target_weights =
        approximate_task_marginal(p, state.chain)
    @show target_weights
    state.target_weights = target_weights
    # smoothing
    state.expectation = 0.1*state.expectation + 0.9*expected_reward
    return nothing
end

function approximate_task_marginal(p::WagnerSearch, traces::Vector)
    # REVIEW: weighted mean?
    # exp_pi = mean(expected_reward_td_rfs, traces)
    scores = mean(wagner_search_scores, traces)
    idx = argmax(scores)
    confidence = scores[idx] / sum(scores)
    confidence, scores
end

function wagner_search_score(object::LandoltC)
    angle_score = abs(cos(2 * object.theta)) # up|down|left|right
    gap_score = abs(cos(object.gap_direction))
    score = angle_score * gap_score
    @show object.theta
    @show angle_score
    @show object.gap_direction
    @show gap_score
    @show score
    score
end

function wagner_search_scores(trace::LTrace)
    state = get_last_state(trace)
    objects = state.objects

    n = length(objects)
    scores = zeros(n)
    @inbounds for i = 1:n
        println("Object IDX: $(i)")
        scores[i] = wagner_search_score(objects[i])
    end
    return scores
end


"""
The confidence of selecting a target.
"""
function expected_reward_wagner_search(trace::LTrace, temp::Float64 = 1.0)
    ws = wagner_search_scores(trace)
    return log(maximum(ws)) - log(sum(ws))
end


function proxy_delta_pi(m::MentalModule{WagnerSearch}, tr::LTrace, i::Int)
    protocol, dm_state = mparse(m)
    pi = expected_reward_wagner_search(dm_state.chain[i])
    new_pi = expected_reward_wagner_search(tr)
    # delta_pi = abs(new_pi - pi)
    delta_pi = logabsdiffexp(new_pi, pi)
    tr, delta_pi
end
