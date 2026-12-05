# Pull requests from the former data repository

Both pull requests were open when `jwj1342/gemma-agent-lab-data` was retired on 2026-12-05.
Their files are included in this folder. Descriptions and comments are copied as written.

## #1 Document ten-case human review for issue 14

Author: liaodid. Opened 2026-11-10 from branch `analysis/issue14-rereading-review`.

### Description

This report integrates human judgments on ten failed trajectories for https://github.com/jwj1342/gemma-agent-lab/issues/14. It separates information novelty, usefulness, and execution status, and documents the output-limit and residual-stderr follow-ups.

Includes the English report and four supporting evidence/progress files. Complete per-call labeling, aggregate rereading rates, success contrasts, and causal validation remain pending. Historical totals are unchanged.

Validation: source-manifest hashes, JSON parsing, local report links, exact staged-file inventory, and staged whitespace checks passed. No model or verifier replay. Please review the definitions against https://github.com/jwj1342/gemma-agent-lab/pull/29.

## #2 Report matched rereading and compaction review for issue 33

Author: liaodid. Opened 2026-11-18 from branch `analysis/issue33-rereading-compaction`.

### Description

This provides the matched rereading review for jwj1342/gemma-agent-lab#33 and the counting/edit definitions requested in #36: nine unique attempts on three tasks, with 270 recorded requests and 57 reads. The historical ten-case L4 review stays separate in data PR #1.

Under the owner-approved November 25 policy v2, cross-compaction rereads are excluded from redundancy counting and reported as **context reacquisition overhead**: potentially necessary given the current context, but still candidates for workflow optimization. The original human judgments remain preserved. Three previously redundant reads become exempt, changing reviewed pre-source-write redundant counts from 2/1 to 0/0 for unresolved/resolved attempts. The 36 other pre-write reads remain individually unadjudicated for usefulness. This is a policy change, not a performance gain or proof of forgetting.

The report distinguishes recorded requests from steps and charged calls, and first editor requests (A), accepted editor calls (B), and confirmed source writes including shell edits (C). Derived CSVs carry explicit policy versions, historical judgments and current counting fields; `policy-revisions.csv` identifies the three changes.

@Sholpan1no, please review the revised policy, the three changed decisions, mixed-range and latest-exposure handling, and the A/B/C boundaries. The broader annotation work remains open.

Validation: 36 source hashes and nine outcomes checked; 270 requests, 71 missing-argument edit requests and 13 released token-drop events verified; all 57 read ranges and latest-exposure links recomputed; original human annotations verified unchanged; v2 rows and grouped counts reconciled. The historical 3,012-request total was checked separately. English content, links, syntax and whitespace checked. No inference or verifier replay. The package includes a reproducible CPU verification script.

[Revised report](https://github.com/jwj1342/gemma-agent-lab-data/blob/analysis/issue33-rereading-compaction/experiments/issue33-rereading-compaction/reading-review.md) · [Unified definitions](https://github.com/jwj1342/gemma-agent-lab-data/blob/analysis/issue33-rereading-compaction/experiments/issue33-rereading-compaction/issue36-definitions.md) · [Verification](https://github.com/jwj1342/gemma-agent-lab-data/blob/analysis/issue33-rereading-compaction/experiments/issue33-rereading-compaction/verification.json)

### Comment by liaodid on 2026-11-25

@Sholpan1no, I have revised this PR under the owner-approved November 25 policy v2 and updated the PR description to match.

Cross-compaction rereads are now excluded from the redundancy count and reported separately as **context reacquisition overhead**. The historical human judgments remain intact; this is a methodology revision, not a change to the traces or task outcomes. It does not establish that the model forgot information or that each exempted read was useful.

Please focus your review on:

- `fastapi_5624 / run-s1 / step 15` and `run-s2 / steps 20, 23`: previously redundant under v1, now exempt under v2.
- The call-level exemption for mixed reads, using each line's latest exposure rather than any earlier read.
- The separation of historical usefulness from current counting, and the 36 pre-source-write reads that remain individually unadjudicated for usefulness.
- The new definitions requested in #36: recorded requests versus steps/charged calls, and the A/B/C edit boundaries including shell edits.

Reviewed pre-source-write redundant counts change from 2/1 to 0/0 for unresolved/resolved attempts. The broader analysis is still open. The updated verification record and CPU verification script check the evidence and counts; no new inference or verifier replay was performed.
