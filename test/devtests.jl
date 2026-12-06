module DevTests

import Test

const GROUPS = ("jacobian", "core", "atlas-worker", "report", "plotting", "all")

# Keep the full suite and the focused selections in the same order.
const ROOT_TESTS = (
    ("test_responses.jl", ("core",)),
    ("test_drives.jl", ("core",)),
    ("test_point_model.jl", ("core",)),
    ("test_jacobian.jl", ("core", "jacobian")),
    ("test_stability.jl", ("core",)),
    ("test_equilibria.jl", ("core",)),
    ("test_certification.jl", ("core",)),
    ("test_certification_io.jl", ("core",)),
    ("test_configurations.jl", ("core",)),
    ("test_simulation.jl", ("core",)),
    ("test_diagnostics.jl", ("core",)),
    ("test_experiments.jl", ()),
    ("test_continuation.jl", ()),
    ("test_periodic_orbits.jl", ()),
    ("test_periodic_continuation.jl", ()),
    ("test_pulse_experiments.jl", ()),
    ("test_basin_rescue.jl", ()),
    ("test_basin_grid.jl", ()),
    ("test_separatrices.jl", ()),
    ("test_basin_rescue_study.jl", ()),
    ("test_input_release_models.jl", ()),
    ("test_input_release_study.jl", ()),
    ("test_narrative_study.jl", ()),
    ("test_input_response_study.jl", ()),
    ("test_input_response_archives.jl", ()),
    ("test_figure_packet_io.jl", ("report",)),
    ("test_figure_redesign.jl", ("report",)),
    ("atlas_report.jl", ("report",)),
    ("atlas_science.jl", ()),
    ("atlas_events.jl", ()),
    ("atlas_normal_forms.jl", ()),
    ("atlas_derivatives.jl", ()),
    ("atlas_difference.jl", ()),
    ("atlas_engine.jl", ("atlas-worker",)),
    ("atlas_storage.jl", ("atlas-worker",)),
    ("atlas_pilot.jl", ("atlas-worker",)),
    ("atlas_targeted.jl", ()),
    ("atlas_targeted_events.jl", ()),
    ("atlas_targeted_engine.jl", ("atlas-worker", "report")),
    ("atlas_targeted_report.jl", ("report",)),
    ("atlas_campaign_engine.jl", ("atlas-worker",)),
    ("atlas_campaign_science.jl", ("report",)),
    ("atlas_campaign.jl", ("report",)),
    ("atlas_campaign_projection.jl", ()),
    ("atlas_campaign_capacity.jl", ()),
    ("atlas_campaign_report.jl", ("report",)),
)

const USAGE = "Usage: julia --project=. test/devtests.jl <$(join(GROUPS, '|'))> (use --project=plotting for plotting)"

count_skips(result) = 0
count_skips(result::Test.Broken) = Int(result.test_type === :skipped)
count_skips(result::Test.DefaultTestSet) = sum(count_skips, result.results; init=0)

function run(group::AbstractString)
    group in GROUPS || throw(ArgumentError("unknown test group $(repr(group)). $USAGE"))

    scope = Module(gensym(:DevTestRun))
    Core.eval(scope, :(include(path) = Base.include(@__MODULE__, path)))
    Core.eval(scope, :(using Test))

    if group == "plotting"
        paths = [joinpath(@__DIR__, "..", "plotting", "test", "runtests.jl")]
    else
        Core.eval(scope, :(using FailureOfInhibition2025))
        Base.include(scope, joinpath(@__DIR__, "test_support.jl"))
        paths = [joinpath(@__DIR__, file) for (file, groups) in ROOT_TESTS
                 if group == "all" || group in groups]
    end

    println("Test group: ", group)
    label = group == "all" ? "FailureOfInhibition2025" : group
    result = Core.eval(scope, quote
        @testset verbose=$(group != "all") $label begin
            for path in $paths
                include(path)
            end
        end
    end)
    println("Skipped assertions: ", count_skips(result))
    return result
end

function main(args)
    if args == ["--help"]
        println(USAGE)
        return
    end
    length(args) == 1 || throw(ArgumentError(USAGE))
    run(only(args))
    return
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    DevTests.main(ARGS)
end
