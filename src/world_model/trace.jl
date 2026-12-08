################################################################################
# Trace methods
################################################################################

gen_fn(::WorldModel) = s_model
const STrace = Gen.get_trace_type(s_model)

function get_last_state(tr::STrace)::WorldState
    t, istate, _ = get_args(tr)
    t == 0 ? istate : last(get_retval(tr))
end

function pretty_state(tr::STrace)
    pretty_state(get_last_state(tr))
end

const LTrace = Gen.get_trace_type(landolt_model)

function get_last_state(tr::LTrace)::WorldState
    t, _... = get_args(tr)
    istate, states = get_retval(tr)
    t === 0 ? istate : states[end]
end
