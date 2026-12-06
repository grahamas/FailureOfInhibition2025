# FailureOfInhibition2025

A Julia 1.10 package for a deterministic, CPU-only, two-population point model.
States are dimensionless active-population fractions ordered `[E, I]` in
`[0,1]^2`. [The model reference](docs/model.md) defines the equations, response
families, coupling convention, numerical methods, and output contracts.
[The analytical notes](docs/theory_notes.md) state the assumptions behind the
equilibrium-ordering and positive-drive restrictions.

The package provides matched monotone-control and failure-of-inhibition models,
equilibrium discovery and local stability, finite-window trajectory diagnostics,
equilibrium and periodic-orbit continuation, pulse experiments, and basin
measurements. Numerical searches report discovered results and unresolved
outcomes; they do not certify a complete attractor set or a biological state.
The trajectory CSV column order is `time,E,I`.

For fixed parameters and constant tonic inputs, [fixed-point certification](docs/fixed_point_certification.md)
provides exhaustive interval coverage of `[0,1/2]^2`, root enclosures, explicit
unresolved regions, and replayable certificates. This API is separate from
multistart discovery and makes no stability or all-attractor claim.

## Current figure study

The five-figure candidate's questions, historical measurements, limits, and
caption requirements are in [the figure study note](docs/figure_redesign_20261006.md).
The parameter registry and protocol are fixed by
`reproducibility/figure_redesign_20261006/cases.toml` and
`experiments/figure_redesign.toml`. The generated candidate packet is outside
the repository. Use Julia
1.10.12 and [the study workflow](reproducibility/figure_redesign_20261006/README.md)
to make new measurements, build a checked packet, and render figures. Final
result selection will determine which data and provenance need an active packet.

## Development

The [zero-drive atlas workflow](docs/zero_drive_atlas.md) explores the model's
dimensionless parameter domain using bounded, resumable jobs. Its reports keep
sampled regions, transition evidence, fixed-parameter certificates, and unknown
territory separate. Start with the bounded benchmark before choosing a pilot
budget.

Use Julia 1.10.12 in the task workspace. Instantiate the root environment once
with `julia --project=. -e 'using Pkg; Pkg.instantiate()'`. For repeated package
edits, start Julia with `julia --startup-file=no --project=.` and run:

```julia
using Revise
include("test/devtests.jl")
DevTests.run("jacobian")
```

Load Revise from your development environment before the package. If Revise is
unavailable, omit that line and restart after source edits. Restart when the
active environment changes or Revise cannot apply an edit. Each focused run
loads fresh test fixtures while reusing the package and its compiled methods.

For a fresh focused run, use
`julia --startup-file=no --project=. test/devtests.jl jacobian`. Select
`core` for the numerical model, `atlas-worker` for worker and storage integration,
or `report` for packet and report integration. Worker tests need Linux with
`bwrap`, `prlimit`, and `setpriv`. Run `plotting` in a separate Julia
process with `--project=plotting`.

At handoff, run the full root suite and the plotting suite in fresh processes:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test(; allow_reresolve=false)'
julia --project=plotting -e 'using Pkg; Pkg.instantiate()'
julia --project=plotting plotting/test/runtests.jl
```

[Current next steps](NEXT_STEPS.md) concern author review of the figure claims
and any further numerical work needed for the final paper. Scientific parameter
choices, biological wording, and manuscript edits remain with the author.
