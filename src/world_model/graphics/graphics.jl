export GraphicsModel, RFGraphics, ReceptiveFields, receptive_fields

include("receptive_field.jl")

"""
Default proportionality constant between a component envelope scale and its
response standard deviation; see [`response_sigmas`](@ref). Must be calibrated
against real observations.
"""
const DEFAULT_NOISE_SCALE = 0.02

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
    "predicted jets: one column per field, one row per jet component"
    means_buf::Matrix{ComplexF64}
    "per-component response scale, same layout as `means_buf`"
    sigmas::Matrix{Float64}
end

function RFGraphics(image_shape::Tuple{Int, Int},
                    initial_fixation::SVector{2, Float32},
                    initial_scene::WorldState;
                    noise_scale::Float64 = DEFAULT_NOISE_SCALE,
                    kwargs...)
    gfs = gabor_receptive_fields(image_shape; kwargs...)
    init_fix = MVector{2, Float32}(initial_fixation)
    n_fields = length(gfs.fields)
    n_comp = n_atoms(gfs)
    means_buf = Matrix{ComplexF64}(undef, n_comp, n_fields)
    sigmas = response_sigmas(gfs, noise_scale)
    return RFGraphics(gfs, init_fix, initial_scene, means_buf, sigmas)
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
                      graphics.fields,
                      graphics.state.objects)

    means = graphics.means_buf
    sample = Matrix{ComplexF64}(undef, size(means))
    @inbounds for i in axes(means, 2)
        for j in axes(means, 1)
            sample[j, i] = means[j, i] 
            # s = graphics.sigmas[j, i]
            # sample[j, i] = means[j, i] + s * randn() + im * s * randn()
        end
    end
    return sample
end

# ------------------------------------------------------------------------------
# Gen Distribution
# ------------------------------------------------------------------------------
struct ReceptiveFields <: Distribution{Matrix{ComplexF64}} end
const receptive_fields = ReceptiveFields()

function Gen.random(::ReceptiveFields, graphics::RFGraphics)
    field_predict(graphics)
end

(::ReceptiveFields)(graphics::RFGraphics) = Gen.random(receptive_fields, graphics)

function Gen.logpdf(::ReceptiveFields,
                    x::AbstractMatrix{ComplexF64},
                    graphics::RFGraphics)
    predict_rf_stats!(graphics.means_buf,
                      SVector(graphics.fixation),
                      graphics.fields,
                      graphics.state.objects)
    return jet_logpdf(x, graphics.means_buf, graphics.sigmas)
end

Gen.has_argument_grads(::ReceptiveFields) = (false,)
Gen.has_output_grad(::ReceptiveFields) = false
Gen.is_discrete(::ReceptiveFields) = false
