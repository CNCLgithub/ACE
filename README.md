# ACE: Adaptive Computation and Eye-movements

> A computational model of active visual perception in Julia.

ACE is a computational cognitive model designed to simulate how human observers allocate visual attention, plan eye movements (saccades and fixations), and perceive dynamic physical environments under resource constraints.

---

## Table of Contents

- [Overview & Scientific Background](#overview--scientific-background)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Repository Structure](#repository-structure)
- [Prerequisites & Installation](#prerequisites--installation)
- [Quickstart & Running Notebooks](#quickstart--running-notebooks)
- [Core Concepts for New Contributors](#core-concepts-for-new-contributors)
- [Citation](#citation)
- [Contributing](#contributing)

---

## Overview & Scientific Background

The human visual system does not process the entire visual field in uniform high resolution: receptor density peaks in the fovea and falls off steeply into the periphery, so the world must be sampled by moving the eyes to regions relevant to the current task.

ACE makes two contributions:

1. **Generative foveal rendering:** an algorithm that projects object-state distributions into predicted sensory observations through generative receptive fields. Field density is concentrated in the central 1–3% of the visual field (the fovea), dropping off steeply into the periphery.
2. **Look where you attend:** a lightweight controller that frames oculomotor selection as a convex objective over a spatial task-relevance map. The objective is a weighted sum of distances from the fixation to the relevance support points, so its minimiser is well defined and is reached by 100 momentum gradient steps over the inferred object positions — a fixation update well inside the 50 ms of one stimulus frame.

---

## Key Features

- **Foveated Receptive-Field Model:** A pure-Julia sensor array with eccentricity-scaled ring spacing, parameterised by foveal floor radius, eccentricity scale, packing density and maximum radius (`generate_receptive_fields` in `src/world_model/graphics/receptive_field.jl`).
- **Sensory Likelihood as a Gen Distribution:** `ReceptiveFields <: Gen.Distribution` maps an `RFGraphics` object holding the current scene and fixation to an `n_rf × 3` RGB observation, with a log-normal readout over receptive-field means.
- **Probabilistic World Model:** A Gen generative function over 2D scenes of coloured discs with Brownian-velocity motion, out-of-bounds reflection and per-step force priors (`s_model`, `time_kernel` in `src/world_model/gen.jl`).
- **Modular Mental Modules:** Four decoupled modules — **Perception** (`PFPerception`), **Planning** (`TargetDesignation`), **Attention** (`AdaptiveComputation`) and **Fixation** (`GDFixation`) — composed in a single `Agent` and advanced by `step_agent!`.
- **Interactive Visualizations:** Luxor.jl rendering of scenes, receptive fields and module state, with Pluto.jl notebooks and a GLMakie gaze-tensor viewer.

---

## System Architecture

```
                 +-------------------------------+
                 |        Physical World         |
                 |  (Objects, Boundaries, Motion)|
                 +---------------+---------------+
                                 | (Ground-truth scene state)
                                 v
+-----------------------------------------------------------------+
|                         ACE Agent                               |
|                                                                 |
|   +---------------------------------------------------------+   |
|   | Sensory Front End (RFGraphics)                          |   |
|   | - Foveated receptive-field geometry                     |   |
|   | - Exact circle-overlap colour means                     |   |
|   | - Log-normal readout -> RGB observation                 |   |
|   +----------------------------+----------------------------+   |
|                                | (Observed RGB matrix)          |
|                                v                                |
|   +---------------------------------------------------------+   |
|   | Perception Module (Gen.jl Particle Filter)              |   |
|   | - Infer 2D Object Positions & Velocities                |   |
|   | - State-tracking PFChain                                |   |
|   +----------------------------+----------------------------+   |
|                                | (Weighted particle traces)     |
|                                v                                |
|   +---------------------------------------------------------+   |
|   | Planning Module (TargetDesignation)                     |   |
|   | - Random-finite-set model of target vs. distractor      |   |
|   | - Marginal collision expectation                        |   |
|   +----------------------------+----------------------------+   |
|                                | (Decision expectation)         |
|                                v                                |
|   +---------------------------------------------------------+   |
|   | Attention Module (AdaptiveComputation)                  |   |
|   | - Impact maps over (x, y, t) latents                    |   |
|   | - Task-relevance-weighted rejuvenation moves            |   |
|   +----------------------------+----------------------------+   |
|                                | (Task-relevance map)           |
|                                v                                |
|   +---------------------------------------------------------+   |
|   | Fixation Module (GDFixation)                            |   |
|   | - Gradient descent on a weighted distance loss          |   |
|   | - Saccade with momentum and jitter                      |   |
|   +----------------------------+----------------------------+   |
|                                                                 |
+--------------------------------+--------------------------------+
                                 | (Fixation update: [x, y])
                                 v
                 +-------------------------------+
                 |        Camera / Gaze          |
                 +-------------------------------+
```

---

## Repository Structure

```text
ACE/
├── Project.toml             # Julia environment; Gen is pinned to a fork, GenRFS to the submodule
├── pyproject.toml           # Python tooling for stimulus conversion only (numpy, pandas, pyreadr)
├── julia/
│   └── GenRFS/              # Submodule: receptive-field geometry and RF distributions
├── notebooks/
│   ├── mot_trial.jl         # End-to-end replay of a converted MOT trajectory
│   ├── fixation.jl          # Reference four-module loop on a sampled scene
│   ├── perception.jl        # RF geometry and perception-module debugging
│   ├── attention.jl         # Adaptive-computation diagnostics
│   ├── target_designation.jl# Planning-module diagnostics
│   ├── wm.jl                # World-model and s_model profiling
│   ├── performance.jl       # Timing of the sensory front end
│   └── rf_sweep.jl          # Receptive-field parameter sweeps
├── scripts/
│   ├── mot_tracks_to_ace.py # MOT/MIT tracks -> ACE trajectory CSV (gzip), metadata, index
│   ├── vs/                  # Visual-search stimulus and gaze reconstruction helpers
│   ├── gaze_tensor_explorer.jl # GLMakie 3-D gaze density viewer
│   ├── test_perception.jl   # Legacy CLI harness (pre-dates the current API)
│   └── world_model.jl       # Legacy world-model snippets
├── src/
│   ├── ACE.jl               # Package root; includes utils, world_model, agent
│   ├── python.jl            # Retained stub, not included by ACE.jl
│   ├── agent/               # Cognitive agent modules
│   │   ├── agent.jl         # Agent, MentalModule, step_agent!
│   │   ├── attention/       # AdaptiveComputation, UniformProtocol, trace partitions
│   │   ├── fixation/        # GDFixation, CentralFixation
│   │   ├── inference/       # PFChain, particle filter and proposals
│   │   ├── perception/      # PFPerception, fovea helpers
│   │   └── planning/        # TargetDesignation and its Gen model
│   ├── world_model/         # Generative scene model and sensor
│   │   ├── world_model.jl   # WorldState, WorldModel, Disc
│   │   ├── motion.jl        # BrownianVel, reflection at the boundaries
│   │   ├── gen.jl           # time_kernel, s_model
│   │   ├── trace.jl         # STrace / PiTrace type aliases
│   │   ├── graphics/
│   │   │   ├── graphics.jl  # RFGraphics, ReceptiveFields distribution
│   │   │   └── receptive_field.jl # Geometry, overlap, forward statistics
│   │   └── visuals.jl       # Luxor.jl paint! and paint_state routines
│   └── utils/               # Math, geometry, fill utilities, distributions
```

---

## Prerequisites & Installation

### 1. Prerequisites
- **Julia (>= 1.12)**: [Download Julia](https://julialang.org/downloads/)
- **Python (>= 3.12)** only for the stimulus-conversion scripts; the model itself has no Python dependency.

### 2. Setup

Clone the repository together with its `GenRFS` submodule:
```bash
git clone --recurse-submodules https://github.com/CNCLgithub/ACE.git
cd ACE
```

Instantiate the Julia environment:
```julia
using Pkg
Pkg.activate(".")
Pkg.instantiate()
```

`Project.toml` resolves `Gen` from `https://github.com/belledon/Gen.jl.git` (branch `patch-json-compat`) and `GenRFS` from the local submodule at `julia/GenRFS`. If the submodule is empty, run `git submodule update --init --recursive`.

For the conversion scripts, install the Python dependencies separately:
```bash
pip install -e .
```

---

## Quickstart & Running Notebooks

### Interactive Pluto Notebook

The current end-to-end example is a replay of a MOT trajectory:
```julia
using Pluto
Pluto.run(notebook="notebooks/mot_trial.jl")
```

The notebook activates the parent project itself. The trajectory path and arena size are set in its `config` block; `scripts/mot_tracks_to_ace.py` produces the required CSV. Once running, each step renders four panels:

1. **Ground Truth Scene:** Exact object states.
2. **Receptive Field Mean ($\mu$):** The observed or predicted RF colour statistics at the current fixation.
3. **Perceptual Belief:** Particle-filter inferences overlaid in real time.
4. **Task Relevance:** The attention and fixation modules' relevance map.

### Running Headless Tests

There is currently no maintained headless test suite. `scripts/test_perception.jl` predates the present API: it calls `RFGraphics` with the old positional signature `((400, 400), 10.0, 2.0, 0.1, S2V32(0, 0), istate)` and references an undefined `steps`. It does not run against the current code. The same applies to `scripts/world_model.jl`.

The equivalent check is to run `notebooks/mot_trial.jl` or `notebooks/fixation.jl` end to end in Pluto.

---

## Core Concepts for New Contributors

### 1. Multiple Dispatch & `paint!` API
All visual elements implement the `paint!` interface in `src/world_model/visuals.jl`:
```julia
paint!(object::Disc, color::AbstractVector; opacity, size_scale) # Paints a scene entity
paint!(rf::AbstractVector, color::S3V; opacity, mode, line_width) # Paints one receptive field
paint_state(graphics::RFGraphics, scene; mode=:mean, show_objects=false)
paint_state(m::MentalModule{PFPerception})                    # Particle cloud of a module
```
Module-level `paint_state` methods are defined alongside each protocol in `src/agent/*/visuals.jl`, so a new protocol can add its own rendering without touching the scene code.

### 2. Pure-Julia Receptive-Field Forward Model
The former Julia–JAX bridge (pinned host buffers wrapped by `np.frombuffer`, JIT kernels in `python/jax_script.py`) has been removed. `RFGraphics` now computes observations in Julia:

- `generate_receptive_fields(image_shape; rf_floor_ratio, ecc_scale_ratio, packing, max_radius_ratio)` builds the field layout once, in image-relative units.
- `predict_rf_stats!` accumulates the exact overlap of every disc with every field (`circle_circle_intersection`) into pre-allocated `means_buf`/`vars_buf`, with no heap allocation in the inner loop.
- `field_predict` samples a log-normal readout around those means; `Gen.logpdf(::ReceptiveFields, ...)` evaluates the matching log-density for the particle filter.

`RFGraphics` is mutable and holds one scene plus one fixation; the generative model calls `sync_scene` to move it forward. The old constructor keywords `target_rf_count`, `fovea_radius_ratio`, `fovea_rf_fraction` and `overlap_density` no longer exist; most notebooks predating commit `9a0ea7f` still pass them and fail until updated.

---

## Citation

```bibtex
@article{belledonne_ace,
  author   = "Belledonne, Mario, Dursun, Oktay, and Yildirim, Ilker",
  title    = "ACE: Adaptive Computation guided Eye-movements in Active Perception",
  journal  = "TBD",
  year     = 2026,
}
```

---

## Contributing

1. Fork the repository.
2. Create a feature branch: `git checkout -b feature/new-analysis`.
3. Commit your changes: `git commit -m "Add feature"`.
4. Push to your fork and submit a Pull Request.
