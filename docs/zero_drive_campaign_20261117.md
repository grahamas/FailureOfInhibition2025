# Bounded zero-drive campaign: finite protocol completed

The third campaign finished its finite exploration and validation schedule,
but its prescribed frozen-base recovery routes failed to recover either
observed multiroot held-out target completely. Each of those two targets had three observed roots; forward
tracking from its selected one-root base reached only one. The prescribed substitution procedure therefore
fails the strong test for these observed multiroot targets. Only one
parameter-selected base and route was tested per target; this does not establish
that every other base or route would fail.
`CompletenessNotCertified` remains the scientific status.

All 254 single-root held-out targets had observed endpoint coverage. Across all
256 held-out targets, coverage was therefore 254/256 targets and 256/260 observed
roots, with neither three-root target fully covered. Of the 254 endpoint-covered
recovery jobs, 251 had no explicit unresolved diagnostics under the finest-level report rules
and three retained internal uncertainty. Endpoint coverage, observed-root matching and
absence of internal diagnostics are separate outcomes; none certifies a
continuous path or a complete root inventory.

All 2,958 assigned jobs were attempted: 2,942 completed execution, 16 returned
unresolved outcomes, and none failed. This establishes completion of the finite
job schedule, not complete discovery of equilibria, branches, attractors or
parameter-space regions.

## What was executed

The run used source revision
`b2d3dbfa3762b3c72303446a908ac2c9ef5a43e1` and the independently reviewed
numerical policy frozen in `atlas_numerics_calibration_v5_20261117/`.
The [bounded protocol](zero_drive_completion_protocol.md) prescribed 2,454
mandatory jobs; eligible proposals generated another 504 bounded investigations.

| Investigation | Assigned | Execution completed | Unresolved |
| --- | ---: | ---: | ---: |
| Replacement targeted protocol, including readiness controls | 22 | 17 | 5 |
| Discovery inventories, three rounds | 1,536 | 1,536 | 0 |
| Predetermined grid-13 audits | 384 | 384 | 0 |
| Eligible continuation and nexus proposals | 72 | 64 | 8 |
| Nexus sections | 16 | 16 | 0 |
| Transverse geometry probes | 320 | 319 | 1 |
| Examined component-pair paths | 96 | 96 | 0 |
| Held-out inventories | 256 | 256 | 0 |
| Frozen-base forward recoveries | 256 | 254 | 2 |
| **Total** | **2,958** | **2,942** | **16** |

“Execution completed” is the saved job status. Completed jobs can retain
unresolved tracking, localization, section or classification diagnostics; their
presence remains visible in the scientific frontier. In particular, execution
of all 96 component-pair paths does not mean that all 96 established structural
preservation: 46 paths established sampled preservation and 50 retained unknown
connections. Path localization recorded 71 transition intervals; 42 reached the
width target and 29 stopped at the split cap. None produced a validated path
event. Audited transitions, preserved sampled inventories, numerical witnesses
and unresolved connections remain distinct evidence types.

Across the full schedule, the reviewed outcome accounting separates 2,914
fully resolved jobs, 28 completed jobs with internal uncertainty, and 16
unresolved jobs. The first two categories together are the 2,942 execution-completed
jobs above; execution status alone does not imply diagnostic resolution.

All 384 predetermined audits and all 256 fresh paired-grid endpoint comparisons
reported agreement. No exploratory periodic proposal qualified under the finite scheduler; the retained
periodic result is a protected readiness control.

The sampled campaign included a nine-root inventory (`job-001262`): four
attracting, four saddle and one repelling equilibrium. It also retained 16
numerically validated exploratory nexus witnesses, ten cusp and six BT tuples. These are
saved numerical observations, not a complete root census or counts of distinct
nexus families. First-observed full structural signatures numbered 71, 21 and
eight across the three rounds, for 100 campaign signatures; this describes the
sampled results rather than the number of dynamical regions.

## Frozen bases and validation boundaries

Before held-out outcomes were available, the campaign froze 8,007 representative
bases for explicit sampled components containing 13,895 eligible inventory
members, 49 additional witnesses, and 256 parameter-only validation routes.
Equal structural signatures alone did not connect components. Singleton
components remain isolated observations with no accepted connecting path; they
are not demonstrated separate regions. The frozen selection hash is
`2babec1a3add2828a3a95c7cdd85446df00232dc8cd011b6ef372f0cee422fee`.

Validation used independent grid-9 and grid-13 endpoint inventories and forward
tracking at 33, 65 and 129 samples. Coverage was 253/256 targets at both 33
and 65 samples and 254/256 at 129; `job-002911` cleared its coarser tracking
uncertainty only at the finest level. The 251-job diagnostic count uses this
finest-level assessment, not absence of every coarser or historical diagnostic.
All observed endpoint roots enter the recovery denominator regardless of
stability, including every observed root of a multiroot target.
Target-origin reverse information cannot establish base-origin forward coverage.
These checks assess observed inventory coverage, sampled path behavior and
remaining numerical uncertainty separately. In `job-002927` and `job-002941`,
one-root bases reached one of three observed target roots at every prescribed
tracking resolution. Among the endpoint-covered jobs, `job-002896` and
`job-002947` retained two failed forward tracks from three-root bases, while
`job-002920` retained an unresolved intermediate structural signature. These
five recovery investigations remain in the frontier; endpoint matching does not erase
their internal evidence.

The two exploration charts have different projected domains: the parameter chart
bounds reduced thresholds directly, while the equilibrium chart bounds
couplings, equilibrium coordinates and inhibitory width before projecting to
thresholds. Their sample counts do not define a uniform measure of parameter
space. Round novelty is descriptive sampled novelty, not a probability that
unobserved regions are absent.

## Retained evidence and replay

The local packet is
`local_audits/zero_drive_atlas_campaign_v3_20261117/`, relative to the repository
container. Its `state.toml` records every job and hash-bound raw result;
`campaign_manifest.toml` and `config.toml` bind the finite design and numerical
policy. `source/` retains the executable snapshot. Numerical arrays remain in
raw results and generated reports reference that evidence.

The report-only build on December 6, 2026 exited successfully. Its retained
outputs, relative to that packet, are:

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `index.html` | 98,985,847 | `597b48e50cbcf5506a3cf15d64fd023b2435318732cb6903a17d11d2825336f8` |
| `campaign_summary.toml` | 43,827,649 | `58b94fe1bf9fe29c9b62f856e205be47e01f600c044d873832c74def3d5600e4` |
| `report_build.toml` | 2,026 | `c9735605eff6af8d70d0031e82e4563b107968fe154d820a13ada6c13b818bdd` |

The compact HTML tables show the first 200 rows and include notices of that
limit; the summary retains all records. A `job_resolved` row flag should not be
read as absence of internal diagnostics: the recovery assessment is the 251,
three and two outcome split described above. Independent scientific and
integrity reviews passed, including checks of all 256 raw recovery results.
The report call took 1,235.332 seconds; the build unit's peak accounted cgroup
memory was 3,698,802,688 bytes, including cache. The previous December 3 build
was interrupted by host reboot and shutdown signals, not an out-of-memory event.

The local browser review, `review_20261206/review.md` within the packet,
passed on the generated HTML. It exercised a cusp filter and revealed and
opened a filtered endpoint; direct browser navigation to the captured raw-result
URL produced a download matching the retained raw result's hash. The review
directory also retains the browser observations and three screenshots. Loading
the report took about one minute in that session; one sampled Chrome renderer
used about 2.75 GiB RSS, which is not a measured peak.

The scientific source revision above identifies the code used for the campaign,
not the repaired report generator. To regenerate the derived reports without
rerunning science, use a clean checkout of the reviewed generator revision
`02d1bbd1b26d366daf06b53ec467d175c325eca3` and the report-only wrapper:

```sh
repository=/path/to/clean/generator/checkout
packet=/home/graham/src/FailureOfInhibition2025/local_audits/zero_drive_atlas_campaign_v3_20261117
wrapper=/home/graham/src/FailureOfInhibition2025/local_audits/atlas_completion_accounting_20261116/generate_report.jl
julia --startup-file=no --project="$repository" "$wrapper" "$repository" "$packet" \
  02d1bbd1b26d366daf06b53ec467d175c325eca3
```

The wrapper checks the generator revision and tracked checkout, verifies the
frozen source and scientific inputs, and retains the report generator's full
campaign input and schedule verification. On successful completion it writes
`index.html`, `campaign_summary.toml` and `report_build.toml` in the packet;
the last records input, generator and output hashes and the invocation. Check
the process exit status and these artifacts before treating a build as complete.

The original first pilot, failed-readiness targeted packet, earlier stopped
campaigns and retired calibrations remain retained. Their bytes, the active
calibration, the new packet, temporary files and reports all count against the
5,000,000,000-byte allowance. After browser cleanup, the final reserved total
was 2,373,963,891 bytes, including a fixed 65,536-byte notes reserve, leaving
2,626,036,109 bytes of headroom. The two stopped campaigns and three retired
calibrations accounted for 510,447,616 bytes. The original pilot and targeted
packet, active calibration, and completed campaign (including final reports and
review files) used 1,863,450,739 bytes. Frozen historical inputs remain provenance,
not newly successful investigations. The earlier failed cusp control remains
explained in the [targeted outcome](zero_drive_targeted_20261111.md).
