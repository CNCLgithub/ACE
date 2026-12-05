export GraphicsModel, RFGraphics, ReceptiveFields, receptive_fields

include("receptive_field.jl")

"""
    $(TYPEDEF)

Generative Receptive Fields graphics model.

$(TYPEDFIELDS)
"""
mutable struct RFGraphics <: GraphicsModel
    "Gabor generative fields in canonical image space"
    fields::RFArray
    "Current fixation point"
    fixation::MVector{2, Float32}
    "Reference to current world state"
    state::WorldState
    "Allocated array for Gabor responses"
    means_buf::Matrix{ComplexF64}
end

function RFGraphics(image_shape::Tuple{Int, Int},
                    initial_fixation::SVector{2, Float32},
                    initial_scene::WorldState;
                    kwargs...)
    gfs = gabor_receptive_fields(image_shape; kwargs...)
    init_fix = MVector{2, Float32}(initial_fixation)
    n_rf = length(geom.fields)
    n_bank = size(banks, 1)
    means_buf = Matrix{ComplexF64}(undef, n_rf, n_bank)
    RFGraphics(fields, init_fix, initial_scene, means_buf)
end

function sync_scene(graphics::RFGraphics, scene::WorldState)
    graphics.state = scene
    return graphics
end

function sync_scene(graphics::RFGraphics, scene::WorldState, fixation::S2V)
    graphics.state = scene
    graphics.fixation[1] = Float32(fixation[1])
    graphics.fixation[2] = Float32(fixation[2])
    return graphics
end

function field_predict(graphics::RFGraphics)
    predict_rf_stats!(graphics.means_buf,
                      SVector(graphics.fixation),
                      graphics.geom,
                      graphics.state.objects)
    
    n_rf = size(graphics.means_buf, 1)
    sample = Matrix{Float32}(undef, n_rf, 3)
    @inbounds for c in 1:3, i in 1:n_rf
        y = logread(graphics.means_buf[i, c]) + SIGMA_Y * randn(Float32)
        sample[i, c] = exp(y) - BETA_LOG
    end
    return sample
end

# ------------------------------------------------------------------------------
# Gen Distribution
# ------------------------------------------------------------------------------
struct ReceptiveFields <: Distribution{Matrix{Float32}} end
const receptive_fields = ReceptiveFields()

function Gen.random(::ReceptiveFields, graphics::RFGraphics)
    field_predict(graphics)
end

(::ReceptiveFields)(graphics::RFGraphics) = Gen.random(receptive_fields, graphics)

function Gen.logpdf(::ReceptiveFields, x::AbstractMatrix{Float32}, graphics::RFGraphics)
    predict_rf_stats!(graphics.means_buf, graphics.vars_buf,
                      graphics.mu_rgb, graphics.var_rgb,
                      SVector(graphics.fixation), graphics.geom, graphics.state.objects)
    return rf_logpdf(x, graphics.means_buf)
end

Gen.has_argument_grads(::ReceptiveFields) = (false,)
Gen.has_output_grad(::ReceptiveFields) = false
Gen.is_discrete(::ReceptiveFields) = false
