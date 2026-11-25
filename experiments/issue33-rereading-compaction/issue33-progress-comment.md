## Definitions requested in #36 and revision to the rereading policy

@jwj1342, I have added the two definitions requested in #36/#37 and revised the existing comparison in [private data PR #2](https://github.com/jwj1342/gemma-agent-lab-data/pull/2).

**What the call total counts.** The historical **3,012** counts recorded tool requests across **108 failed attempts**, including rejected requests and retries. It is neither model steps nor harness-charged calls. The separate matched #33 sample has nine unique attempts on three tasks and 270 recorded requests. These overlapping datasets must not be added together, and not all historical requests were manually reviewed.

**What counts as an edit attempt.** A is the first recorded `edit_file`/`write_file` request, including rejected requests and temporary-file targets. B is the first accepted editor call. C is the first confirmed project-source write, including evidenced shell/Python edits. The main pre-edit comparison uses C, with A retained for earlier comparisons. A request, an accepted tool response, an actual mutation, an intended modification, and independent task resolution are distinct. Shell editing attempts are recorded separately rather than silently changing historical A.

**Policy revision.** Previously, I judged some cross-compaction rereads redundant based on repeated content and apparent usefulness. Under v2, they are excluded from the redundancy count and reported separately as **context reacquisition overhead**. Such reads may be necessary given the available context while remaining candidates for workflow optimization. Exemption does not establish forgetting or usefulness, and all calls and their costs remain counted.

The policy uses the existing >2,500-token-drop proxy and each repeated line's latest exposure in the same source version. Any supported crossing exempts that read call, with mixed old/new line counts retained. A later reread after those lines have already been refreshed is not exempt without another intervening signal. Missing evidence stays uncertain.

Three historical redundant judgments are affected: `fastapi_5624 / run-s1 / step 15`, and `fastapi_5624 / run-s2 / steps 20 and 23`. Among the reviewed reads before C, counted redundant reads change from **2 to 0 in unresolved attempts** and **1 to 0 in resolved attempts**. The five wholly repeated pre-C reads now comprise four cross-compaction exemptions and one useful confirmation without a signal. The other 36 pre-C reads remain individually unadjudicated for usefulness; zero does not mean all reads were necessary.

The original human judgments are preserved, and the revised report, derived tables, manifest and verification record are consistent under v2. The traces, request totals and independent outcomes are unchanged. This is a methodological revision, not a performance gain.

One correction to the #37 example: the 59 malformed requests without recovery are from `fastapi_5624 / run-s2`; recovery through a shell edit after 12 malformed requests is from `rich_3506 / run-s1`. These are different tasks, not two seeds of the same FastAPI task.

[Unified definitions](https://github.com/jwj1342/gemma-agent-lab-data/blob/analysis/issue33-rereading-compaction/experiments/issue33-rereading-compaction/issue36-definitions.md) · [Revised comparison](https://github.com/jwj1342/gemma-agent-lab-data/blob/analysis/issue33-rereading-compaction/experiments/issue33-rereading-compaction/reading-review.md)

Validation: 36 released source hashes, nine outcomes, 270 requests, 71 missing-argument editor requests and 13 token-drop events checked; all 57 read-range/exposure records and group summaries recomputed. The historical 3,012-request total was reconciled separately. No new inference or verifier replay.

The definitions deliverable is complete; the broader annotation work and teammate review remain open. @Sholpan1no, please review the v2 policy, the three affected calls, and the separation of historical utility judgments from the current redundancy count.
