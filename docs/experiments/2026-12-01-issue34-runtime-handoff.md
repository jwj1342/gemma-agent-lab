# Issue #34 runtime handoff (2026-12-01)

The initial CPU feasibility work established a source of mined tasks and two official verifier examples.
The maintainer's November 26 Shanghai-time update adds full official controls, an offline Trillium
bundle and a smaller PR diff. The assignment remains open until those outputs are accepted.

| Deliverable | Evidence |
| --- | --- |
| Source inventory and permissions | #41, approved by the maintainer |
| Provisional cohort | 105 tasks over seven repositories, selected from 220 legacy rc=0/1 rows |
| Full official CPU controls | 105 of 105 checked, 94 accepted, in `junzhejiao/issue34-official-controls-105-20261201` version 1 |
| Trillium transfer | [Private data release](https://github.com/jwj1342/gemma-agent-lab-data/releases/tag/issue34-mined-offline-20261201), ten verified parts and a checksum |
| Candidate timing preflight | 1,602.834 wall seconds on four NVIDIA L4s in `junzhejiao/issue34-l4-calibration-20261201` version 1 |
| H100 session budget | 4 minutes and 28 calls, with a separate comparison against actual L4 time |
| Review | PR #42 keeps the mined tooling and moves the control gate to the #26 batch notebook |

The [runtime receipt](../../resource/manifests/issue34-runtime-20261201.json) preserves all 105 control
rows and the 94 accepted IDs in frozen order. Click 34, tomlkit 26, mobly 17, lark 8, sqlparse 7 and
ml_collections 2 passed. Exclusions are five arrow tasks with failed gold tests, two ml_collections
tasks with pytest usage/collection status, and four mobly tasks without verifier exit codes. Preserve
the exclusions rather than substituting tasks after examining controls. The accepted set has 18 terse,
69 concrete and 7 design statements. There are 25 leak-flagged and 69 unflagged tasks.

The L4 run compiled, attempted three tasks with valid controls and independently resolved rich_3454.
Rich_3506 reached the 8-minute agent cap and fastapi_9753 failed verification. Agent times were
249.4, 480.0 and 321.3 seconds. The whole notebook spent 1,436.9 seconds in batch inference and 76.6
seconds in the three verification phases. Scaling those per-task components to 120 tasks, keeping the
remaining setup fixed, gives an illustrative 45,571 wall seconds (12.66 hours). Three tasks provide a
calibration point and do not establish a representative scorer runtime or a final-candidate measurement.

The local offline ZIP contains 105 pinned snapshots, 31 wheels, public/verification JSONL and a manifest.
Archive length is 50,853,325 bytes and SHA-256 is
`7ca1cc22dad8c6e0ff5ed0d879a90cd2d65ca8812e24df666eff119fc45a52cd`.
The separately built local bundle has its own byte identities. Revalidate the selected tasks in the
target Trillium environment. The original measured Kaggle bundle and its input digest map are available
through the CPU notebook output.

Download the ten parts and the checksum from the private release using a team account, then use a
datamover to stage the verified archive on Trillium. From the download directory:

```bash
cat issue34-mined-offline-20261201.zip.part-{01..10} > issue34-mined-offline-20261201.zip
sha256sum -c issue34-mined-offline-20261201.zip.sha256
```

Use `tasks.public.jsonl` for agent access and `tasks.jsonl` for independent verification. The original
pinned official Python runtime is a separate prerequisite. Trillium receipt and smoke results are pending.

## Recovery procedure

1. Inspect the CPU log for `VERIFIER_RESULT` records and the final `VERIFIER_SUMMARY`. Require exactly one
   row for each original manifest ID, then freeze the passing subset. Record excluded IDs and error
   reasons. Keep all IDs from the provisional draw in the report, including incomplete controls.
2. Retrieve CPU output `mined-verifier/data/` (snapshots, wheels and full task JSONL) and
   `mined-verifier/inputs.json`. The latter records each snapshot/wheel hash and the pinned wheelhouse
   inventory. The per-task frozen public manifests live in each task's `inputs/`. The local synchronous
   alternative is `scripts/build_mined_eval_bundle.py` with the original IDs and public source inventory.
   The private release is the workstation-built copy. Verify each hash before use.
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
