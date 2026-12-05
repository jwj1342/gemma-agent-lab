# Former `gemma-agent-lab-data` repository

This folder holds everything from the team's separate data repository,
`jwj1342/gemma-agent-lab-data`, which was moved here on 2026-12-05 and then retired.
Its original description read: "Team-only data bundles for gemma-agent-lab (contains Competition
Data derivatives; do not redistribute)". The traces and bundles derive from the competition's public
tasks.

## Files

Paths inside the manifests and scripts below are relative to this folder.

| Folder | Content | Origin |
| --- | --- | --- |
| [experiments/heredoc-fix-v9-v29/](experiments/heredoc-fix-v9-v29/README.md) | Five raw v9 inference traces behind the official-v29 smoke results | `main`, Xuanlin Guo, 2026-10-17 |
| [experiments/issue14-rereading-review/](experiments/issue14-rereading-review/reading-review.md) | Ten-case human review of rereading for issue #14 | data-repo PR #1, Di Liao, 2026-11-10 |
| [experiments/issue33-rereading-compaction/](experiments/issue33-rereading-compaction/reading-review.md) | Matched rereading and compaction review for issue #33, with the issue #36 definitions | data-repo PR #2, Di Liao, 2026-11-18 to 2026-11-25 |

The two data-repo pull requests were still open when the repository was retired. Their descriptions
and comments are kept in [pull-requests.md](pull-requests.md).

## Release bundles

The fifteen data releases now live in this repository's releases under the same tags, with the same
assets. Each release keeps its original notes below a short migration note.

| Tag | Content | Assets | Size |
| --- | --- | ---: | ---: |
| [`abc-budget-h100-handoff-20261122`](https://github.com/jwj1342/gemma-agent-lab/releases/tag/abc-budget-h100-handoff-20261122) | H100 budget sweep handoff (ABC, 87 runs) | 1 | 0.0 MB |
| [`budgetfit-dev-r4`](https://github.com/jwj1342/gemma-agent-lab/releases/tag/budgetfit-dev-r4) | Budget-fit dev runs r4 (3 seeds, all tasks) | 2 | 0.7 MB |
| [`budgetfit-eight-seeds-20261115`](https://github.com/jwj1342/gemma-agent-lab/releases/tag/budgetfit-eight-seeds-20261115) | Budget-fit: eight H100 seeds for the success/failure review | 2 | 8.7 MB |
| [`failure-call-audit-r1`](https://github.com/jwj1342/gemma-agent-lab/releases/tag/failure-call-audit-r1) | Failure call audit r1: reviewed cases and corrected statistics | 2 | 1.9 MB |
| [`issue34-mined-offline-20261201`](https://github.com/jwj1342/gemma-agent-lab/releases/tag/issue34-mined-offline-20261201) | Issue 34 mined evaluation input bundle | 12 | 50.9 MB |
| [`issue35-idris-v24-handoff-20261130`](https://github.com/jwj1342/gemma-agent-lab/releases/tag/issue35-idris-v24-handoff-20261130) | Issue #35 Idris v24 six-tool H100 handoff | 1 | 0.0 MB |
| [`issue35-issue38-dev-h100-results-20261201`](https://github.com/jwj1342/gemma-agent-lab/releases/tag/issue35-issue38-dev-h100-results-20261201) | Issues #35 and #38: Idris v24 and recover, H100 dev results (2026-12-01) | 2 | 5.8 MB |
| [`issue38-edit-file-retry-h100-pilot-20261123`](https://github.com/jwj1342/gemma-agent-lab/releases/tag/issue38-edit-file-retry-h100-pilot-20261123) | Issue #38 paired H100 pilot for edit_file recovery | 1 | 0.0 MB |
| [`issue38-edit-file-retry-h100-results-20261125`](https://github.com/jwj1342/gemma-agent-lab/releases/tag/issue38-edit-file-retry-h100-results-20261125) | Issue #38 paired H100 pilot: results (10 attempts) | 1 | 0.5 MB |
| [`issue38-recover-dev-h100-handoff-20261201`](https://github.com/jwj1342/gemma-agent-lab/releases/tag/issue38-recover-dev-h100-handoff-20261201) | Issue #38 recover dev H100 handoff | 1 | 0.0 MB |
| [`kaggle-l4-r5`](https://github.com/jwj1342/gemma-agent-lab/releases/tag/kaggle-l4-r5) | Kaggle 4×L4 cohort runs r5 (budget-fit, C2, C2-seed1, C2+recover, C3) | 2 | 1.1 MB |
| [`repaired-r6`](https://github.com/jwj1342/gemma-agent-lab/releases/tag/repaired-r6) | Repaired + natural C2 trajectories r6 (pilot) | 2 | 0.2 MB |
| [`sft-data-r2`](https://github.com/jwj1342/gemma-agent-lab/releases/tag/sft-data-r2) | Compact LoRA SFT data (run 20261010-swe-lora-protocol-r2) | 2 | 11.1 MB |
| [`trajectories-r3`](https://github.com/jwj1342/gemma-agent-lab/releases/tag/trajectories-r3) | Verified agent trajectories r3 (31 resolved, 6 tasks) | 2 | 0.2 MB |
| [`trajectory-call-labels-r1`](https://github.com/jwj1342/gemma-agent-lab/releases/tag/trajectory-call-labels-r1) | Trajectory call labels r1 (18 budget-fit successes) | 2 | 0.0 MB |
