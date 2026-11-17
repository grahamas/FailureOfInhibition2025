module AtlasCampaignProjectionTests
using Test,TOML,SHA,LinearAlgebra
const ATLAS_LIGHTWEIGHT_COORDINATOR=true
for name in ("core.jl","science.jl","pilot.jl","storage.jl","engine.jl","report.jl","campaign.jl")
    include(joinpath(@__DIR__,"..","scripts","atlas",name))
end

# Previous reader retained every parsed scientific diagnostic. It is a test-only
# differential oracle for the scheduler's already frozen payload contracts.
function legacy_campaign_records(output,state;before_validation=true)
    records=Dict(key=>Dict{String,Any}[] for key in ("points","paths","events","cycles","sections","audit_exclusions"))
    for job in sort(state["jobs"];by=j->j["id"])
        role=campaign_role(job)
        role in ("replacement","") && continue
        before_validation && startswith(role,"validation") && continue
        result=pilot_result(output,job)
        if role=="audit"
            rows=result===nothing ? [] : get(get(result,"evidence",Dict()),"audits",[])
            passed=job["status"]=="completed" && result!==nothing && get(result,"status","")=="completed" &&
                length(rows)==1 && get(only(rows),"status","")=="agreement_observed"
            passed || push!(records["audit_exclusions"],Dict("source_job"=>get(job["payload"],"training_source_job",""),
                "reason"=>"direct_grid9_grid13_audit_disagreement_or_unresolved"))
        end
        job["status"]=="completed" && result!==nothing || continue
        get(result,"status","")=="completed" || continue
        for key in ("points","paths","events","cycles","sections"), (index,raw) in enumerate(get(get(result,"evidence",Dict()),key,[]))
            raw isa AbstractDict || throw(ArgumentError("campaign evidence must contain records"))
            push!(records[key],merge(deepcopy(raw),Dict("source_job"=>job["id"],
                "source_evidence_reference"=>campaign_evidence_reference(job,key,index,raw),"campaign_role"=>role,
                "campaign_shell"=>get(job["payload"],"campaign_shell",0),"campaign_chart"=>get(job["payload"],"campaign_chart",""))))
        end
    end
    records
end
struct LegacyRecordsRoot
    path::String
end
pilot_result(output::LegacyRecordsRoot,job)=pilot_result(output.path,job)
campaign_records(output::LegacyRecordsRoot,state;before_validation=true)=legacy_campaign_records(output.path,state;before_validation=before_validation)
struct PreloadedRecordsRoot
    records::Dict{String,Vector{Dict{String,Any}}}
end
campaign_records(output::PreloadedRecordsRoot,state;before_validation=true)=output.records

parameters(a=0.)=Dict{String,Any}("A"=>0.,"B"=>0.,"C"=>0.,"D"=>0.,"a"=>a,"b"=>0.,"h"=>2.,"r"=>1.)
function point(id,a,signature;audit_only=false)
    Dict{String,Any}("id"=>id,"parameters"=>parameters(a),"signature"=>signature,"audit_only"=>audit_only,
        "roots"=>[Dict("state"=>state,"stability"=>"Attracting","spectrum"=>"ComplexConjugateSpectrum",
            "ratio_partition"=>Dict("intervals"=>[Dict("stability"=>"unresolved","probe"=>1.)])) for state in ([.41,.2],[.21,.1])],
        "attempts"=>[Dict("seed"=>[.123,.321],"candidate"=>[.41,.2],"residual"=>1e-14,
            "validation"=>"AdmissibleCandidate","solver_status"=>"ReturnCode.Success","reasons"=>String[]) for _ in 1:81])
end
function add_result!(output,state,payload,evidence;status="completed",followups=Any[])
    job=register_atlas_job!(state,payload)
    raw=Dict("status"=>status,"evidence"=>evidence,"followups"=>followups,"executed_job"=>merge(payload,Dict("id"=>job["id"])))
    atomic_toml(joinpath(output,job["result_file"]),raw)
    job["status"]=status;job["result_hash"]=bytes2hex(sha256(read(joinpath(output,job["result_file"]))))
    job
end
function fixture(output)
    state=Dict{String,Any}("jobs"=>Dict{String,Any}[],"campaign"=>Dict{String,Any}())
    inventory=Dict{String,Any}[]
    for (index,(id,a,signature)) in enumerate((("a0",0.,"signature-A"),("a128",.4,"signature-A"),("b0",2.,"signature-B"),("b128",2.4,"signature-B")))
        p=point(id,a,signature)
        payload=Dict("kind"=>"discovery","queue"=>"discovery","campaign_role"=>"inventory","campaign_stage"=>"round1_inventory",
            "campaign_round"=>1,"campaign_shell"=>1,"campaign_chart"=>"parameter","fixture_index"=>index)
        follow=[Dict("kind"=>kind,"queue"=>"events","params"=>parameters(a),"state"=>[.41,.2],"origin_point"=>id) for kind in ("continuation","nexus","periodic")]
        job=add_result!(output,state,payload,Dict("points"=>[p]);followups=follow);push!(inventory,job)
    end
    for (group,offset,signature,firstjob,lastjob) in (("a",0.,"signature-A",inventory[1],inventory[2]),("b",2.,"signature-B",inventory[3],inventory[4]))
        points=[point("$group-fresh0",offset,signature;audit_only=true)]
        append!(points,[point("$group-mid$i",offset+.4i/128,signature) for i in 1:127])
        append!(points,[point("$group-fresh128",offset+.4,signature;audit_only=true),point("$group-grid13-first",offset,signature;audit_only=true),point("$group-grid13-last",offset+.4,signature;audit_only=true)])
        ids=vcat(["$(group)0"],["$group-mid$i" for i in 1:127],["$(group)128"])
        path=Dict{String,Any}("id"=>"$group-path","from"=>first(ids),"to"=>last(ids),"status"=>"completed","sample_ids"=>ids,
            "validated"=>true,"signature_preserved"=>true,"forward_tracking_unambiguous"=>true,"audit_agreement"=>true,"tracking_guard_failures"=>String[],
            "forward_tracking"=>Dict("attempts"=>[Dict("forward"=>Dict("candidate"=>[.41,.2]),"reverse_check"=>Dict("candidate"=>[.41,.2])) for _ in 1:129]))
        payload=Dict("kind"=>"campaign_path","queue"=>"events","campaign_role"=>"component_path","campaign_stage"=>"round1_component_paths",
            "campaign_round"=>1,"campaign_shell"=>1,"campaign_chart"=>"parameter","from"=>point(first(ids),offset,signature),"to"=>point(last(ids),offset+.4,signature))
        add_result!(output,state,payload,Dict("points"=>points,"paths"=>[path],"campaign_paths"=>[Dict("forward_tracking"=>path["forward_tracking"])]))
    end
    for (index,status) in enumerate(("completed","unresolved"))
        payload=Dict("kind"=>"campaign_audit","queue"=>"events","campaign_role"=>"audit","campaign_stage"=>"round1_audit",
            "campaign_round"=>1,"campaign_shell"=>1,"campaign_chart"=>"parameter","training_source_job"=>inventory[2index-1]["id"])
        add_result!(output,state,payload,Dict("audits"=>[Dict("status"=>status=="completed" ? "agreement_observed" : "disagreement_or_unresolved")]);status=status)
    end
    nexus=Dict{String,Any}("id"=>"nexus","kind"=>"bt","classification"=>"bt","validated"=>true,"status"=>"numerically_validated",
        "parameters"=>parameters(),"state"=>[.41,.2],"parameter_pair"=>["A","r"],"coefficients"=>Dict("quadratic"=>.2),"attempts"=>[fill(.123,8) for _ in 1:100])
    section=Dict("kind"=>"section","queue"=>"events","params"=>parameters(),"state"=>[.41,.2],"parameter_pair"=>["A","r"],"nexus_type"=>"bt")
    add_result!(output,state,Dict("kind"=>"nexus","queue"=>"events","campaign_role"=>"proposal","campaign_stage"=>"round1_proposals",
        "campaign_round"=>1,"campaign_shell"=>1,"campaign_chart"=>"parameter"),Dict("events"=>[nexus]);followups=[section])
    for (kind,key,role) in (("periodic","cycles","proposal"),("section","sections","nexus_section"))
        witness=Dict("id"=>"$kind-witness","kind"=>kind,"classification"=>"validated-$kind","nexus_type"=>"bt","status"=>"completed","validated"=>true,
            "samples"=>[Dict("parameters"=>parameters(),"attempts"=>[fill(.123,8) for _ in 1:20]) for _ in 1:48])
        add_result!(output,state,Dict("kind"=>kind,"queue"=>"events","campaign_role"=>role,"campaign_stage"=>"round1_nexus_sections",
            "campaign_round"=>1,"campaign_shell"=>1,"campaign_chart"=>"parameter"),Dict(key=>[witness]))
    end
    samples=[Dict("params"=>parameters(a),"accepted_index"=>1024+index,"design_position"=>index) for (index,a) in enumerate((.1,2.1))]
    design=[Dict("round"=>4,"stream"=>"shell1/parameter/mask00","shell"=>1,"chart"=>"parameter","mask"=>0,"samples"=>samples)]
    manifest=Dict{String,Any}("design"=>design)
    for payload in campaign_sample_jobs(manifest,4;validation=true)
        evidence=Dict("points"=>[point("validation-grid9-$(payload["accepted_index"])",payload["params"]["a"],"signature-A"),point("validation-grid13-$(payload["accepted_index"])",payload["params"]["a"],"signature-A")])
        add_result!(output,state,payload,evidence)
    end
    state,manifest
end

@testset "Projection retains guard absence, ineligibility, root order, and raw references" begin
    p=point("point",0.,"signature")
    p["eligible_for_regions"]=false
    projected=campaign_record_projection("points",p)
    @test !haskey(projected,"point_id")
    @test projected["eligible_for_regions"]===false
    @test getindex.(projected["roots"],"state")==getindex.(p["roots"],"state")
    @test !haskey(projected,"attempts") && all(Set(keys(root))==Set(["state"]) for root in projected["roots"])
    @test isempty(atlas_region_components([projected],Any[]))
    path=Dict("id"=>"guardless","from"=>"a","to"=>"b","validated"=>true,"status"=>"completed")
    projected_path=campaign_record_projection("paths",path)
    @test !haskey(projected_path,"tracking_guard_failures")
    @test isempty(campaign_connection_paths(Dict("paths"=>[projected_path])))
    @test_throws ArgumentError campaign_record_projection("points",Dict("roots"=>[Dict("candidate"=>[.2,.1])]))
    p["point_id"]="alternate-id"
    @test campaign_record_projection("points",p)["point_id"]=="alternate-id"
end

@testset "Bounded scheduler records reproduce legacy payloads and frozen selections" begin
    mktempdir() do output
        state,manifest=fixture(output);root=LegacyRecordsRoot(output)
        old=legacy_campaign_records(output,state);new=campaign_records(output,state)
        @test Base.summarysize(new)<Base.summarysize(old)÷10
        @test Base.summarysize(new)<1_500_000
        for key in ("points","paths","events","cycles","sections")
            @test length(old[key])==length(new[key])
            @test getindex.(old[key],"source_evidence_reference")==getindex.(new[key],"source_evidence_reference")
        end
        @test old["audit_exclusions"]==new["audit_exclusions"]
        all_old=legacy_campaign_records(output,state;before_validation=false)
        all_new=campaign_records(output,state;before_validation=false)
        @test length(all_new["points"])==length(new["points"])+4
        @test getindex.(all_old["points"],"source_evidence_reference")==getindex.(all_new["points"],"source_evidence_reference")
        @test all(!haskey(row,"attempts") && !haskey(row,"forward_tracking") && !haskey(row,"samples") for rows in values(new) for row in rows)
        @test campaign_proposal_jobs(root,state,1)==campaign_proposal_jobs(output,state,1)
        @test campaign_path_jobs(root,state,2)==campaign_path_jobs(output,state,2)
        @test campaign_nexus_jobs(root,state,1)==campaign_nexus_jobs(output,state,1)
        legacy_state=deepcopy(state);projected_state=deepcopy(state)
        old_selection=campaign_freeze_bases!(root,legacy_state,manifest)
        new_selection=campaign_freeze_bases!(output,projected_state,manifest)
        @test old_selection==new_selection
        @test legacy_state["campaign"]["base_selection_hash"]==projected_state["campaign"]["base_selection_hash"]
        @test campaign_recovery_jobs(root,legacy_state)==campaign_recovery_jobs(output,projected_state)
        @test length(new_selection["routes"])==2
        @test length(new_selection["event_witnesses"])==3
        job=first(state["jobs"]);path=joinpath(output,job["result_file"])
        open(path,"a") do io;write(io,"\n# changed raw evidence\n");end
        @test_throws ArgumentError campaign_records(output,state)
    end
end

# Optional read-only replay against an already completed packet. Normal tests
# remain self-contained; the full raw legacy reader is deliberately bounded to
# one job at a time so this regression check cannot recreate its aggregate heap.
if haskey(ENV,"ATLAS_CAMPAIGN_PROJECTION_PACKET")
    @testset "Actual packet schema and previously frozen bases" begin
        output=ENV["ATLAS_CAMPAIGN_PROJECTION_PACKET"]
        state=TOML.parsefile(joinpath(output,"state.toml"))
        manifest=TOML.parsefile(joinpath(output,"campaign_manifest.toml"))
        frozen_hash="2babec1a3add2828a3a95c7cdd85446df00232dc8cd011b6ef372f0cee422fee"
        @test state["campaign"]["base_selection_hash"]==frozen_hash
        @test toml_digest(state["campaign"]["base_selection"])==frozen_hash
        observed=Set{Tuple{String,String}}()
        for job in sort(state["jobs"];by=j->j["id"])
            role=campaign_role(job)
            role in ("replacement","") && continue
            startswith(role,"validation") && continue
            job["status"]=="completed" || continue
            schema=(role,job["kind"])
            schema in observed && continue
            push!(observed,schema)
            subset=Dict("jobs"=>[job])
            legacy=legacy_campaign_records(output,subset)
            projected=campaign_records(output,subset)
            @test legacy["audit_exclusions"]==projected["audit_exclusions"]
            for key in ("points","paths","events","cycles","sections")
                @test length(legacy[key])==length(projected[key])
                for (raw,row) in zip(legacy[key],projected[key])
                    @test row["source_evidence_reference"]==raw["source_evidence_reference"]
                    @test all(isequal(value,raw[field]) for (field,value) in row if field!="roots")
                    if key=="points" && haskey(raw,"roots")
                        @test row["roots"]==[Dict("state"=>r["state"]) for r in raw["roots"]]
                        @test campaign_point_input(row)==campaign_point_input(raw)
                    elseif key in ("events","cycles","sections")
                        @test campaign_witness_input(row)==campaign_witness_input(raw)
                    end
                end
            end
        end
        records=campaign_records(output,state)
        @info "Projected completed packet record heap" bytes=Base.summarysize(records) counts=Dict(key=>length(rows) for (key,rows) in records)
        replay=Dict{String,Any}("campaign"=>Dict{String,Any}())
        selection=campaign_freeze_bases!(PreloadedRecordsRoot(records),replay,manifest)
        @test selection==state["campaign"]["base_selection"]
        @test replay["campaign"]["base_selection_hash"]==frozen_hash
    end
end
end
