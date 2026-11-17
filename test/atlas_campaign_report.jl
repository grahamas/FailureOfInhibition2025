module CampaignReportTests
using Test,TOML,SHA
include(joinpath(@__DIR__,"..","scripts","atlas","report.jl"))
include(joinpath(@__DIR__,"..","scripts","atlas","campaign_report.jl"))
function fixture(;n=0,status="pending",result_status=status,role="inventory",round=1)
    jobs=[Dict("id"=>"j$i","status"=>status,"payload"=>Dict("campaign_role"=>role,"campaign_round"=>round,"campaign_shell"=>1,"campaign_chart"=>"parameter","boundary_mask"=>0)) for i in 1:n]
    results=Dict{String,Any}()
    for job in jobs
        status=="pending" && continue
        id=job["id"]
        results[id]=Dict("status"=>result_status,"source_result"=>"results/$id.toml","evidence"=>Dict("points"=>[Dict("id"=>"p$id","signature"=>"one_attractor","roots"=>[Dict("state"=>[0.1,0.2])])]))
    end
    (;jobs,results,state=Dict("campaign"=>Dict("stage"=>"round1_inventory","bases_frozen"=>false)),manifest=Dict(),config=Dict(),issues=Dict{String,Any}[])
end
@testset "Empty, failed-control, partial, and finished execution" begin
    empty=campaign_report_summary(fixture())
    @test empty["status"]["resolved"]==0
    @test empty["completeness"]=="CompletenessNotCertified"
    data=fixture(n=20);data.jobs[1]["status"]="failed"
    summary=campaign_report_summary(data)
    @test summary["status"]["pending"]==19
    @test summary["status"]["attempted"]==1
    @test summary["status"]["resolved"]==0
    @test length(summary["unresolved_frontier"])==20
    partial=fixture(n=2,status="completed",result_status="unresolved")
    summary=campaign_report_summary(partial)
    @test summary["status"]["execution_completed"]==2
    @test summary["status"]["resolved"]==0
    @test isempty(summary["graph"]["sampled_components"])
    complete=campaign_report_summary(fixture(n=2,status="completed"))
    @test complete["status"]["resolved"]==2
    @test length(complete["graph"]["sampled_components"])==2 # equal signature never connects
    @test isempty(complete["graph"]["edges"])
end
@testset "No held-out leakage and explicit components" begin
    training=fixture(n=129,status="completed")
    ids=["pj$i" for i in 1:129]
    edge=Dict("id"=>"path","from"=>first(ids),"to"=>last(ids),"sample_ids"=>ids,"status"=>"completed","validated"=>true,"signature_preserved"=>true,"forward_tracking_unambiguous"=>true,"audit_agreement"=>true,"tracking_guard_failures"=>String[])
    training.results["j1"]["evidence"]["paths"]=[edge]
    summary=campaign_report_summary(training)
    @test length(summary["graph"]["sampled_components"])==1
    @test summary["graph"]["edges"][1]["kind"]=="sampled_structural_preservation"
    edge["audit_agreement"]=false
    @test length(campaign_report_summary(training)["graph"]["sampled_components"])==129
    @test campaign_report_summary(training)["graph"]["edges"][1]["kind"]=="uncertainty"
    held=campaign_report_summary(fixture(n=2,status="completed",role="validation_inventory",round=4))
    @test isempty(held["graph"]["sampled_components"])
    @test all(r->r["saved_resolved_inventory_records"]==0,held["round_novelty"])
end
@testset "Presentation discloses bounded claims and raw source links" begin
    data=fixture(n=1,status="completed")
    data.results["j1"]["evidence"]["points"][1]["id"]="<script>"
    summary=campaign_report_summary(data)
    io=IOBuffer();_campaign_render_html(io,summary,data);html=String(take!(io))
    @test occursin("&lt;script&gt;",html)
    @test !occursin("<summary>inventory · <script>",html)
    @test occursin("CompletenessNotCertified",html)
    @test occursin("projected domains differ",html)
    @test occursin("missing-region probability",html)
    @test occursin("results/j1.toml",html)
    @test occursin("Frozen before validation: false",html)
    @test occursin("256 held-out",html)
    @test !haskey(summary["graph"]["nodes"][1],"roots") # do not duplicate raw numerical tuples
end
@testset "Graph endpoints link only to established evidence nodes" begin
    data=fixture(n=1,status="completed")
    summary=campaign_report_summary(data)
    push!(summary["graph"]["edges"],Dict("kind"=>"uncertainty","from"=>"pj1","to"=>"missing-witness"))
    io=IOBuffer();_campaign_render_html(io,summary,data);html=String(take!(io))
    @test occursin("From evidence</a>",html)
    @test occursin("To evidence: unresolved endpoint (missing-witness)",html)
    @test !occursin("href=#"*_campaign_anchor("missing-witness"),html)
    @test !occursin("From inventory</a>",html)
end
@testset "Unresolved classification and direct audit exclusion" begin
    data=fixture(n=1,status="completed")
    data.results["j1"]["evidence"]["points"][1]["signature"]="unresolved_spectrum"
    summary=campaign_report_summary(data)
    @test summary["status"]["resolved"]==0
    @test isempty(summary["graph"]["sampled_components"])
    data=fixture(n=1,status="completed")
    push!(data.jobs,Dict("id"=>"audit","status"=>"failed","payload"=>Dict("campaign_role"=>"audit","training_source_job"=>"j1")))
    summary=campaign_report_summary(data)
    @test isempty(summary["graph"]["sampled_components"])
    @test !summary["graph"]["nodes"][1]["eligible"]
    data.state["campaign"]["base_selection"]=Dict("entries"=>[Dict("point_id"=>"pj1","members"=>["pj1"],"roots"=>[Dict("raw_numerics"=>999)],"parameters"=>Dict("A"=>1.0))])
    @test !haskey(campaign_report_summary(data)["bases"]["entries"][1],"roots")
end
@testset "Completed execution retains explicit unresolved scientific records" begin
    function path_packet(record)
        data=fixture(n=1,status="completed",role="component_path")
        data.results["j1"]["evidence"]["paths"]=[merge(Dict{String,Any}("id"=>"interval1","from"=>"pj1","to"=>"pj1","status"=>"signature_change_observed","crosscheck_agreement"=>true,"validated"=>false,"continuous_coverage_certified"=>false,"completeness"=>"CompletenessNotCertified"),record)]
        data
    end
    clean=path_packet(Dict())
    summary=campaign_report_summary(clean)
    @test summary["status"]["execution_completed"]==1
    @test summary["status"]["fully_resolved"]==1
    @test summary["status"]["completed_with_unresolved"]==0
    @test isempty(summary["unresolved_frontier"])
    @test summary["graph"]["edges"][1]["kind"]=="sampled_transition"
    for (fields,reason) in ((Dict("tracking_guard_failures"=>["missing_root"]),"tracking_guard_failures"),
                            (Dict("audit_agreement"=>false),"audit_disagreement_or_unresolved"),
                            (Dict("localization_stop_reason"=>"split_cap"),"localization_split_cap"),
                            (Dict("localization_stop_reason"=>"inventory_cap"),"localization_inventory_cap"),
                            (Dict("corrector_status"=>"unresolved_corrector_cap"),"unresolved_corrector_cap"))
        data=path_packet(fields);summary=campaign_report_summary(data)
        @test summary["status"]["execution_completed"]==1
        @test summary["status"]["fully_resolved"]==0
        @test summary["status"]["completed_with_unresolved"]==1
        @test summary["graph"]["nodes"][1]["eligible"] # execution eligibility unchanged
        @test any(row->get(row,"record_id","")=="interval1" && get(row,"reason","")==reason && row["source_job"]=="j1" && row["source_result"]=="results/j1.toml",summary["unresolved_frontier"])
        io=IOBuffer();_campaign_render_html(io,summary,data);html=String(take!(io))
        @test occursin(reason,html)
        @test occursin("completed with unresolved evidence",html)
    end
    transition=path_packet(Dict())
    push!(transition.results["j1"]["evidence"]["paths"],Dict("id"=>"whole-path","kind"=>"unknown_connection","status"=>"unresolved","validated"=>false,"audit_agreement"=>true,"forward_tracking_unambiguous"=>true,"tracking_guard_failures"=>String[]))
    @test campaign_report_summary(transition)["status"]["fully_resolved"]==1
    @test isempty(campaign_report_summary(transition)["unresolved_frontier"])
    transition.results["j1"]["evidence"]["paths"][1]["crosscheck_agreement"]=false
    @test campaign_report_summary(transition)["status"]["fully_resolved"]==0
    # A candidate is unresolved only when its saved diagnostics say so.
    clean.results["j1"]["evidence"]["events"]=[Dict("id"=>"trace","kind"=>"trace_zero","status"=>"candidate","validated"=>false)]
    @test campaign_report_summary(clean)["status"]["fully_resolved"]==1
    clean.results["j1"]["evidence"]["events"][1]["status"]="unresolved_corrector"
    @test campaign_report_summary(clean)["status"]["fully_resolved"]==0
end
@testset "Frozen inputs are mandatory" begin
    mktempdir() do output
        for name in ("state.toml","config.toml","campaign_manifest.toml")
            write(joinpath(output,name),"")
        end
        @test_throws ArgumentError campaign_report_data(output)
        write(joinpath(output,"index.html"),"previous")
        @test_throws ArgumentError write_campaign_report(output)
        @test read(joinpath(output,"index.html"),String)=="previous"
    end
end
end

module CampaignReportContractTests
using Test
const R=getfield(parentmodule(@__MODULE__),:CampaignReportTests)
const container=parentmodule(@__MODULE__)
function packet(jobs,results)
    (;jobs,results,state=Dict(),manifest=Dict(),config=Dict(),issues=[])
end
@testset "Event labels and incident intervals use adapter fields" begin
    data=R.fixture(n=2,status="completed",role="component_path")
    data.results["j1"]["evidence"]["events"]=[Dict("id"=>"fold","kind"=>"fold","validated"=>true,"status"=>"completed","source_interval_id"=>"interval"),Dict("id"=>"trace","kind"=>"trace_zero","validated"=>false,"status"=>"candidate","source_interval_id"=>"interval")]
    data.results["j1"]["evidence"]["paths"]=[Dict("id"=>"interval","from"=>"pj1","to"=>"pj2","status"=>"crosscheck_disagreement","crosscheck_agreement"=>false,"linked_event_ids"=>["fold","trace"])]
    graph=R.campaign_evidence_graph(data)
    witnesses=filter(n->n["node_type"]=="event_witness",graph["nodes"])
    @test Set(n["display_label"] for n in witnesses)==Set(["numerically_validated_fold_witness","trace_zero_candidate"])
    sides=filter(e->e["kind"]=="event_side_context",graph["edges"])
    @test length(sides)==4
    @test all(e->e["status"]=="unresolved_incident_interval" && !e["interval_validation_inferred_from_event"],sides)
end
if isdefined(container,:AtlasCampaignScienceTests)
    const E=getfield(container,:AtlasCampaignScienceTests)
    @testset "Actual adapter outputs populate compact campaign report" begin
        p=E.parameters();q=copy(p);q["a"]=.2
        left=E.point("left",p);right=E.point("right",q)
        path_result=E.execute_campaign_job(Dict("kind"=>"campaign_path","id"=>"path","from"=>left,"to"=>right),Dict();point_solver=E.fake_point,track_solver=E.fake_tracks)
        jobs=[Dict("id"=>id,"status"=>"completed","payload"=>Dict("campaign_role"=>id=="path" ? "component_path" : "inventory","campaign_round"=>1)) for id in ("left","right","path")]
        results=Dict(id=>Dict("status"=>"completed","source_result"=>"results/$id.toml","evidence"=>id=="path" ? path_result["evidence"] : Dict("points"=>[id=="left" ? left : right])) for id in ("left","right","path"))
        summary=R.campaign_report_summary(packet(jobs,results))
        @test first(path_result["evidence"]["paths"])["validated"]
        @test length(summary["graph"]["sampled_components"])==1
        @test summary["status"]["fully_resolved"]==3
        @test length(only(summary["graph"]["sampled_components"]))==129
        @test count(e->e["kind"]=="fixed_parameter_inventory_audit",summary["graph"]["edges"])==4
        base=E.point("base",p);base["point_id"]="base"
        target=E.point("held",p;roots=[E.root(.3),E.root(.4)])
        result=E.execute_campaign_job(Dict("kind"=>"campaign_recovery","id"=>"recovery","base"=>base,"target_parameters"=>p,"campaign_target_job"=>"held-job","validation_evidence"=>Dict("points"=>[target]),"validation_inventory_status"=>"completed"),Dict();point_solver=E.fake_point,track_solver=E.fake_tracks)
        recovery_job=Dict("id"=>"recovery","status"=>result["status"],"payload"=>Dict("campaign_role"=>"validation_recovery","campaign_round"=>4,"campaign_mask"=>15,"campaign_target_job"=>"held-job"))
        summary=R.campaign_report_summary(packet([recovery_job],Dict("recovery"=>Dict("status"=>result["status"],"source_result"=>"results/recovery.toml","evidence"=>result["evidence"]))))
        recovery=only(summary["recoveries"])
        @test recovery["target_job_id"]=="held-job"
        @test recovery["observed_target_root_count"]==2
        @test recovery["matched_target_roots"]==1
        @test !recovery["forward_target_coverage"]
        @test recovery["sampled_structural_preservation"]=="not_assessed"
        @test summary["coverage_ledger"][1]["boundary_mask"]=="15"
        @test isempty(summary["graph"]["sampled_components"])
    end
else
    @testset "Actual adapter integration requires science fixture module" begin
        @test_skip false
    end
end
if isdefined(container,:AtlasCampaignTests)
    const C=getfield(container,:AtlasCampaignTests)
    @testset "Actual scheduler strata retain boundary masks" begin
        manifest=C.fixture_manifest()
        samples=C.campaign_sample_jobs(manifest,1)
        sample=first(filter(p->p["campaign_mask"]==15,samples))
        job=Dict("id"=>"scheduled","status"=>"pending","payload"=>sample)
        ledger=only(R.campaign_report_summary(packet([job],Dict()))["coverage_ledger"])
        @test ledger["boundary_mask"]=="15"
        @test ledger["chart"]==sample["campaign_chart"]
    end
else
    @testset "Actual scheduler integration requires scheduler fixture module" begin
        @test_skip false
    end
end
end

# Exercise execute_job's real evidence wrapping with a deterministic saved-event
# producer. No numerical solver is run by this fixture.
module CampaignReportScientificWrapperTests
using Test
include(joinpath(@__DIR__,"..","scripts","atlas","science.jl"))
execute_event_job(job,config)=deepcopy(job["saved_event"])
const R=getfield(parentmodule(@__MODULE__),:CampaignReportTests)
function wrapped_summary(kind,record)
    result=execute_job(Dict{String,Any}("id"=>"scientific","kind"=>kind,"saved_event"=>record),Dict{String,Any}())
    job=Dict("id"=>"scientific","status"=>result["status"],"payload"=>Dict("campaign_role"=>kind=="section" ? "nexus_section" : "proposal"))
    data=(;jobs=[job],results=Dict("scientific"=>Dict("status"=>result["status"],"source_result"=>"results/scientific.toml","evidence"=>result["evidence"])),state=Dict(),config=Dict(),manifest=Dict(),issues=[])
    R.campaign_report_summary(data)
end
@testset "Real scientific wrapper preserves section and cycle uncertainties" begin
    for termination in ("unresolved_event_rank","unresolved_corrector","unresolved_saved_tuple_residual")
        raw=Dict("status"=>"sampled","section_samples"=>Any[],"transition_curves"=>[Dict("event"=>"fold","direction"=>1,"termination"=>termination)])
        summary=wrapped_summary("section",raw)
        @test summary["status"]["execution_completed"]==1
        @test summary["status"]["fully_resolved"]==0
        @test any(row->get(row,"reason","")=="termination:"*termination && row["record_id"]=="sections/1/transition_curves/1" && row["source_result"]=="results/scientific.toml",summary["unresolved_frontier"])
    end
    for termination in ("step_limit","parameter_boundary","initial_point_not_on_event_locus")
        @test wrapped_summary("section",Dict("status"=>"sampled","section_samples"=>Any[],"transition_curves"=>[Dict("termination"=>termination)]))["status"]["fully_resolved"]==1
    end
    for sample in (Dict("status"=>"sampled","equilibria"=>Any[]),Dict("status"=>"sampled","equilibria"=>[Dict("stability"=>"StabilityUnresolved")]),Dict("status"=>"outside_admissible_domain"))
        @test wrapped_summary("section",Dict("status"=>"sampled","section_samples"=>[sample]))["status"]["fully_resolved"]==0
    end
    for orbit in (Dict("validation"=>"PeriodicOrbitUnresolved"),Dict("validation"=>"NumericallyValidatedPeriodicOrbit","stability"=>"PeriodicOrbitStabilityUnresolved"))
        @test wrapped_summary("periodic",Dict("status"=>"numerically_validated","orbit"=>orbit))["status"]["fully_resolved"]==0
    end
    for termination in ("initial_equilibrium_unresolved","initial_orbit_unresolved","initial_phase_unresolved","initial_tangent_unresolved","minimum_step")
        @test wrapped_summary("periodic",Dict("status"=>"numerically_validated","branches"=>[Dict("termination"=>termination)]))["status"]["fully_resolved"]==0
    end
end
@testset "Replacement summaries and refinement scope" begin
    job=Dict("id"=>"replacement","status"=>"completed","payload"=>Dict("campaign_role"=>"replacement"))
    function diagnostics(evidence)
        R._campaign_unresolved_diagnostics(job,Dict("status"=>"completed","source_result"=>"results/replacement.toml","evidence"=>evidence))
    end
    for branch in (Dict("finite_outcome"=>"unresolved_96_step_limit"),Dict("prefix_comparison"=>Dict("status"=>"shared_prefix_disagreement_or_unresolved")),Dict("points"=>[Dict("stability"=>"StabilityUnresolved")]))
        @test !isempty(diagnostics(Dict("targeted_continuations"=>[Dict("branches"=>[branch])])) )
    end
    @test !isempty(diagnostics(Dict("targeted_transitions"=>[Dict("initial_brackets"=>[Dict("source_endpoint_inventories_reproduced"=>false,"source_endpoint_comparisons"=>[Dict("status"=>"disagreement_or_unresolved")])])])) )
    @test !isempty(diagnostics(Dict("targeted_recoveries"=>[Dict("terminal_grid_comparison"=>Dict("status"=>"disagreement_or_unresolved"))])))
    @test !isempty(diagnostics(Dict("targeted_recoveries"=>[Dict("independent_points"=>[Dict("id"=>"independent","signature"=>"unresolved_search","roots"=>Any[])])])) )
    record=Dict{String,Any}("base_origin_target_coverage"=>true,"levels"=>[Dict("grid_size"=>33,"base_origin_target_coverage"=>false),Dict("grid_size"=>129,"base_origin_target_coverage"=>true)],"original_level17"=>Dict("status"=>"unresolved"),"attempts"=>[Dict("status"=>"unresolved")])
    @test isempty(diagnostics(Dict("targeted_recoveries"=>[record])))
    record["levels"][2]["reverse_target_origin_base_coverage"]=false
    rows=diagnostics(Dict("targeted_recoveries"=>[record]))
    @test length(rows)==1
    @test rows[1]["reason"]=="reverse_target_origin_base_coverage_not_established"
    @test rows[1]["record_id"]=="targeted_recoveries/1/levels/2"
    @test record["base_origin_target_coverage"] # reporting does not alter forward evidence
    @test isempty(diagnostics(Dict("events"=>[Dict("kind"=>"fold","validated"=>false,"status"=>"candidate")])))
    @test !isempty(diagnostics(Dict("events"=>[Dict("kind"=>"fold","validated"=>false,"status"=>"candidate","coefficients"=>Dict("resolved"=>false,"reason"=>"unresolved_zero_eigenvalue_pairing"))])))
end
end

module CampaignRecordIdentityTests
using Test
const R=getfield(parentmodule(@__MODULE__),:CampaignReportTests)
@testset "Actual idless nexus schema preserves every source record" begin
    data=R.fixture(n=24,status="completed",role="proposal")
    for (index,job) in enumerate(data.jobs)
        classification=index<=10 ? "cusp" : index<=16 ? "bt" : "candidate_cusp"
        raw=Dict("classification"=>classification,"validated"=>index<=16,"status"=>index<=16 ? "numerically_validated" : "unresolved","state"=>[0.1,0.2],"parameters"=>Dict("A"=>1.0),"scope"=>"local_numerical_witness")
        job["result_hash"]=repeat("a",64)
        data.results[job["id"]]["evidence"]["events"]=[raw]
    end
    graph=R.campaign_evidence_graph(data)
    nodes=filter(n->n["node_type"]=="event_witness",graph["nodes"])
    @test length(nodes)==24
    @test count(n->n["validated"]===true,nodes)==16
    @test count(n->n["classification"]=="cusp",nodes)==10
    @test count(n->n["classification"]=="bt",nodes)==6
    @test count(n->n["classification"]=="candidate_cusp",nodes)==8
    @test all(n->n["identity_scope"]=="saved_record_reference_only",nodes)
    @test all(n->n["source_evidence_reference"]["evidence_key"]=="events" && n["source_evidence_reference"]["record_index"]==1 && n["source_evidence_reference"]["result_hash"]==repeat("a",64),nodes)
    @test all(n->n["source_evidence_reference"]["source_result"]=="results/$(n["source_job"]).toml",nodes)
    @test all(n->!haskey(n,"state") && !haskey(n,"parameters"),nodes) # numerical tuple remains once, at exact raw reference
    original=Dict(n["source_job"]=>n["id"] for n in nodes)
    reverse!(data.jobs)
    @test Dict(n["source_job"]=>n["id"] for n in R.campaign_evidence_graph(data)["nodes"] if n["node_type"]=="event_witness")==original
end
@testset "Record positions, namespaces and explicit event links" begin
    data=R.fixture(n=2,status="completed",role="proposal")
    raw=Dict("classification"=>"cusp","validated"=>true,"status"=>"numerically_validated")
    data.results["j1"]["evidence"]=Dict{String,Any}(data.results["j1"]["evidence"])
    data.results["j1"]["evidence"]["events"]=Any["ignored_nonrecord",raw,copy(raw),merge(raw,Dict("id"=>"declared"))]
    data.results["j2"]["evidence"]["events"]=[copy(raw)]
    graph=R.campaign_evidence_graph(data)
    nodes=filter(n->n["node_type"]=="event_witness",graph["nodes"])
    @test length(nodes)==4
    @test length(unique(n["id"] for n in nodes))==4 # repeated tuples remain separate records
    @test Set(n["source_evidence_reference"]["record_index"] for n in nodes if n["source_job"]=="j1")==Set([2,3,4])
    @test any(n->n["id"]=="event:declared",nodes)
    fallback=first(filter(n->n["identity_scope"]=="saved_record_reference_only",nodes))["id"]
    push!(data.results["j1"]["evidence"]["events"],merge(raw,Dict("id"=>fallback)))
    graph=R.campaign_evidence_graph(data)
    @test length(unique(n["id"] for n in graph["nodes"]))==length(graph["nodes"])
    @test any(n->n["id"]=="event:"*fallback,graph["nodes"])
end
@testset "Sections, cycles, neighbors and chart seeds retain source semantics" begin
    data=R.fixture(n=1,status="completed",role="replacement")
    data.jobs[1]["payload"]["target_role"]="control"
    evidence=data.results["j1"]["evidence"]
    evidence["sections"]=[Dict("status"=>"sampled","validated"=>true,"witness_role"=>"local_neighborhood_witness","scope"=>"bounded sampled section")]
    evidence["cycles"]=[Dict("status"=>"numerically_validated","validated"=>true,"scope"=>"protected_actual_model_control")]
    evidence["events"]=[Dict("kind"=>"local_neighborhood_witness","validated"=>true,"scope"=>"sampled_section_neighbors_only"),Dict("kind"=>"branch_termination","termination"=>"step_limit"),Dict("status"=>"completed","origin"=>"algebraic_fold_chart","state"=>[0.1,0.2],"params"=>Dict("A"=>1.0))]
    nodes=R.campaign_evidence_graph(data)["nodes"]
    @test Set(n["node_type"] for n in nodes)==Set(["inventory","section_witness","cycle_witness","neighborhood_witness","continuation_termination","event_observation"])
    witnesses=filter(n->n["node_type"]!="inventory",nodes)
    @test all(n->n["control_scope"] && n["discovery_yield_eligible"]===false,witnesses)
    section=only(filter(n->n["node_type"]=="section_witness",nodes))
    @test section["witness_role"]=="local_neighborhood_witness"
    @test section["scope"]=="bounded sampled section"
    @test section["source_evidence_reference"]["evidence_key"]=="sections"
    seed=only(filter(n->n["node_type"]=="event_observation",nodes))
    @test seed["status"]=="completed"
    @test seed["validated"]=="unreported"
    @test seed["classification"]=="unreported"
    @test seed["display_label"]=="unclassified_saved_observation"
    @test seed["source_evidence_reference"]["record_index"]==3
    io=IOBuffer();R._campaign_render_html(io,R.campaign_report_summary(data),data);html=String(take!(io))
    @test occursin("section_witness",html) && occursin("cycle_witness",html)
    @test occursin("results/j1.toml",html)
end
end

module CampaignProjectionTests
using Test,TOML,SHA
const R=getfield(parentmodule(@__MODULE__),:CampaignReportTests)
function project(data)
    results=Dict(j["id"]=>R._campaign_project_result(j,data.results[j["id"]]) for j in data.jobs if haskey(data.results,j["id"]))
    merge(data,(;results))
end
@testset "Compact results preserve complete summary and ordered uncertainty" begin
    data=R.fixture(n=2,status="completed",role="component_path")
    evidence=data.results["j1"]["evidence"]
    evidence["paths"]=[Dict("id"=>"interval","from"=>"pj1","to"=>"pj2","status"=>"signature_change_observed","crosscheck_agreement"=>true,"linked_event_ids"=>["fold"])]
    evidence["events"]=[Dict("id"=>"fold","kind"=>"fold","validated"=>true,"source_interval_id"=>"interval")]
    evidence["sections"]=[Dict("status"=>"sampled","transition_curves"=>[Dict("termination"=>"unresolved_corrector")])]
    evidence["cycles"]=[Dict("status"=>"numerically_validated","orbit"=>Dict("stability"=>"PeriodicOrbitStabilityUnresolved"))]
    evidence["targeted_continuations"]=[Dict("branches"=>[Dict("finite_outcome"=>"unresolved_96_step_limit")])]
    evidence["recoveries"]=[Dict("base_point_id"=>"pj1","observed_target_root_count"=>3,"matched_target_roots"=>1,"base_origin_target_coverage"=>false,"terminal_grid_comparison"=>Dict("status"=>"agreement_observed"))]
    projected=project(data)
    @test R.campaign_report_summary(data)==R.campaign_report_summary(projected)
    @test !haskey(projected.results["j1"]["evidence"],"targeted_continuations")
    @test any(row->get(row,"reason","")=="finite_outcome:unresolved_96_step_limit",R.campaign_report_summary(projected)["unresolved_frontier"])
    @test R._campaign_project_result(data.jobs[1],projected.results["j1"])===projected.results["j1"]
    before=IOBuffer();after=IOBuffer()
    R._campaign_render_html(before,R.campaign_report_summary(data),data)
    R._campaign_render_html(after,R.campaign_report_summary(projected),projected)
    @test take!(before)==take!(after)
end
@testset "Rich work logs are released after diagnostics are cached" begin
    data=R.fixture(n=1,status="completed",role="component_path")
    raw=data.results["j1"];evidence=raw["evidence"]
    attempts=[Dict("seed"=>[index/10000,.2],"candidate"=>[.1,.2],"status"=>"unresolved","message"=>repeat("work",64)*string(index)) for index in 1:4000]
    evidence["points"][1]["attempts"]=attempts
    evidence["points"][1]["roots"]=[Dict("state"=>[.1,.2],"ratio_partition"=>Dict("intervals"=>[Dict("stability"=>"unresolved")]),"rich_metadata"=>collect(1:20000))]
    evidence["campaign_paths"]=[Dict("forward_tracking"=>Dict("attempts"=>attempts),"endpoint_comparisons"=>[Dict("status"=>"agreement_observed")])]
    evidence["recoveries"]=[Dict("observed_target_root_count"=>1,"matched_target_roots"=>1,"base_origin_target_coverage"=>true,"levels"=>[Dict("grid_size"=>33,"base_origin_forward"=>Dict("attempts"=>attempts)),Dict("grid_size"=>129,"base_origin_forward"=>Dict("attempts"=>attempts))])]
    compact=R._campaign_project_result(data.jobs[1],raw)
    @test R._campaign_unresolved_diagnostics(data.jobs[1],raw)==R._campaign_unresolved_diagnostics(data.jobs[1],compact)
    @test any(row->row["reason"]=="stability:unresolved",R._campaign_unresolved_diagnostics(data.jobs[1],compact))
    @test !haskey(compact["evidence"]["points"][1],"attempts")
    @test compact["evidence"]["points"][1]["roots"]==[nothing]
    @test !haskey(compact["evidence"]["campaign_paths"][1],"forward_tracking")
    @test !haskey(compact["evidence"]["recoveries"][1],"levels")
    @test Base.summarysize(compact)<Base.summarysize(raw)÷20
    @test R.campaign_report_summary(data)==R.campaign_report_summary(project(data))
end
@testset "Projection retains raw positions, malformed root eligibility and cache trust" begin
    data=R.fixture(n=1,status="completed",role="component_path")
    data.results["j1"]["evidence"]=Dict{String,Any}(data.results["j1"]["evidence"])
    data.results["j1"]["evidence"]["events"]=Any["ignored",Dict("classification"=>"cusp","validated"=>true)]
    data.results["j1"]["evidence"]["points"][1]["roots"]=Dict("invalid_shape"=>Dict("state"=>[.1,.2]))
    projected=project(data)
    @test R.campaign_report_summary(data)==R.campaign_report_summary(projected)
    @test isempty(R.campaign_report_summary(projected)["graph"]["sampled_components"])
    @test only(filter(n->n["node_type"]=="event_witness",R.campaign_evidence_graph(projected)["nodes"]))["source_evidence_reference"]["record_index"]==2
    raw=deepcopy(data.results["j1"]);raw["_report_projection_cache"]=Dict("success"=>false,"diagnostics"=>[])
    @test R._campaign_success(data.jobs[1],raw)
    changed=deepcopy(data.jobs[1]);changed["status"]="pending"
    @test_throws ArgumentError R._campaign_success(changed,projected.results["j1"])
end
@testset "Reader checks hash before retaining a compact result" begin
    mktempdir() do directory
        path=joinpath(directory,"result.toml")
        result=Dict("status"=>"completed","evidence"=>Dict("points"=>[Dict("id"=>"p","signature"=>"resolved","roots"=>[Dict("state"=>[.1,.2])])]))
        open(io->TOML.print(io,result),path,"w")
        job=Dict("id"=>"job","status"=>"completed","result_hash"=>bytes2hex(sha256(read(path))),"payload"=>Dict("campaign_role"=>"inventory"))
        compact,status,_=R._campaign_read_projected_result(path,job,"results/job.toml")
        @test isempty(status)
        @test compact["_report_projection_cache"] isa R.CampaignReportProjectionCache
        @test R._campaign_success(job,compact)
        write(path,"corrupt")
        @test R._campaign_read_projected_result(path,job,"results/job.toml")[2]=="unverified_result"
        job["result_hash"]=bytes2hex(sha256(read(path)))
        @test R._campaign_read_projected_result(path,job,"results/job.toml")[2]=="unreadable_result"
    end
end
end

module CampaignEarlyDispatchTests
using Test,TOML
include(joinpath(@__DIR__,"..","scripts","atlas","report.jl"))
include(joinpath(@__DIR__,"..","scripts","atlas","campaign.jl"))
const generic_reads=Ref(0)
const campaign_calls=Ref(0)
atlas_report_data(output)=begin generic_reads[]+=1;error("generic raw corpus reader reached") end
write_campaign_report(output)=begin campaign_calls[]+=1;"campaign-dispatched" end
@testset "Real campaign marker dispatch precedes generic corpus loading" begin
    mktempdir() do output
        function inputs(state,config)
            open(io->TOML.print(io,state),joinpath(output,"state.toml"),"w")
            open(io->TOML.print(io,config),joinpath(output,"config.toml"),"w")
        end
        inputs(Dict("protocol"=>CAMPAIGN_PROTOCOL,"jobs"=>[]),Dict("protocol"=>CAMPAIGN_PROTOCOL))
        @test write_report(output)=="campaign-dispatched"
        @test campaign_calls[]==1 && generic_reads[]==0
        inputs(Dict("campaign"=>Dict(),"jobs"=>[]),Dict("protocol"=>CAMPAIGN_PROTOCOL))
        @test_throws ArgumentError write_report(output)
        @test campaign_calls[]==1 && generic_reads[]==0
        inputs(Dict("jobs"=>[]),Dict())
        exception=try write_report(output);nothing catch err;err end
        @test exception isa ErrorException && occursin("generic raw corpus reader reached",sprint(showerror,exception))
        @test generic_reads[]==1 && campaign_calls[]==1
    end
end
end
