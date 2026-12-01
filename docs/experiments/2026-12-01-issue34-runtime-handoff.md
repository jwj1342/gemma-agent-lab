# Issue #34 runtime handoff (2026-12-01)

The initial CPU feasibility work established a source of mined tasks and two official verifier examples.
The maintainer's November 26 Shanghai-time update adds full official controls, an offline Trillium
bundle and a smaller PR diff. The assignment remains open until those outputs are accepted.

| Deliverable | Evidence |
| --- | --- |
| Source inventory and permissions | #41, approved by the maintainer |
| Provisional cohort | 105 tasks over seven repositories, selected from 220 legacy rc=0/1 rows |
| Full official CPU controls | `junzhejiao/issue34-official-controls-105-20261201` version 1 |
| Candidate timing preflight | `junzhejiao/issue34-l4-calibration-20261201` version 1 |
| H100 session budget | 4 minutes and 28 calls, with a separate comparison against actual L4 time |
| Review | PR #42 keeps the mined tooling and moves the control gate to the #26 batch notebook |

## Recovery procedure

1. Inspect the CPU log for `VERIFIER_RESULT` records and the final `VERIFIER_SUMMARY`. Require exactly one
   row for each original manifest ID, then freeze the passing subset. Record excluded IDs and error
   reasons. Keep all IDs from the provisional draw in the report, including incomplete controls.
2. Retrieve CPU output `mined-verifier/data/` (snapshots, wheels and full task JSONL) and
   `mined-verifier/inputs.json`. The latter records each snapshot/wheel hash and the pinned wheelhouse
   inventory. The per-task frozen public manifests live in each task's `inputs/`. The local synchronous
   alternative is `scripts/build_mined_eval_bundle.py` with the original IDs and public source inventory.
   Verify each hash before transfer and provide the maintainer an authenticated, team-accessible copy.
3. Use the official starter image, CPU controls and v31 verifier for the final cohort. For Trillium,
   the standard competition suite also expects graph and embedding artifacts. A mined-task runner
   needs to use the supplied bundle directly and avoid those mounts for an agent with graph tools disabled.
   Stage the offline sandbox dependency setup alongside the runtime. Validate one task in an allocation
   before requesting the full H100 batch. The Trillium operating guide applies on the cluster.
4. Read `L4_TIMING_RESULT` from the calibration notebook and the archived runtime manifest. Record
   hardware, setup, control, inference and grading time, task counts and terminal errors. The archived
   budget-fit bundle is the fixed timing reference selected by #36. It uses Gemma 4 31B v2 without LoRA,
   8 minutes / 28 calls / 240-second command timeout / 80 turns and vLLM seed 42. ZIP SHA-256 is
   `58d0ef4039c841290f312c4d6b9da31081cc95d419c01ec4bb87f0a124a70b08`.
5. The approximately 120-task candidate measurement is conditional on final candidate selection and
   measured cost. Use fresh quota evidence and preserve a distinct run for each batch. Historical L4
   rates imply 47,871–52,407 wall seconds for 120 tasks and 95,742–104,814 billed seconds, before any
   additional per-batch setup. The stated scorer cap in #26 is 43,200 seconds.

The original workstation run directory is `runs/2026-12-01-recovery-review/`. It contains frozen notebooks,
preparation metadata, quota snapshots, the GitHub assignment snapshot, raw log streams and test outputs.
Only the small reports and runtime tooling belong in Git. Reuse the existing kernel versions when collecting
evidence. A new push starts execution.

## Teacher study measurement correction

The published #43 snapshot at `15f5519b` contains ten detailed rows. Eight teacher repairs passed the
official verifier. Six passed with their first frozen patch, including tenacity_645 after a harness-only
retry. Two patches changed after verifier feedback. Two cases in the table were deferred. Across the
12 proposed tasks, w3lib_338 was also deferred outside the table and tenacity_615 was unattempted.
The partial graph supplied one observed new fact. This is descriptive single-trajectory evidence.
The maintainer paused further #39 experiments through December 2.
