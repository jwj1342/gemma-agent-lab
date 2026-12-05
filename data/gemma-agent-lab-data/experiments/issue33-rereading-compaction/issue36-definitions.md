# Counting units, edit boundaries, and revised rereading policy

Owner: liaodid. Date: 2026-11-25.
Status: owner-approved revision for teammate review and submission in the existing PR.
Distribution: team-only. Proposed clarification for Issues #33, #36, and #37.

The owner has decided to exclude cross-compaction rereads from the redundancy count. This report states that revised policy, answers the two definitions requested in [Issue #36](https://github.com/jwj1342/gemma-agent-lab/issues/36), and shows its effect on the existing nine-attempt review. It does not represent completed teammate review or a new experiment.

## 1. What does the call total count?

**The historical total of 3,012 counts recorded tool requests across 108 failed attempts. It is neither a count of model steps nor a count of successfully executed or budget-charged calls.**

The released classifier iterates over each trace's `steps`, then over the entries in each step's `tool_calls`. Each recorded entry contributes one request, including a rejected request, a malformed request, or an unchanged retry. A tool response is not counted again. Text that merely describes an intended tool call is not a recorded request.

| Unit | Definition | Reporting rule |
| --- | --- | --- |
| Attempt | One task execution under a specified configuration and run/seed | Different seeds are separate attempts; duplicate release copies are counted once. |
| Trace step | An original trace record identified by `step_id` | A step can contain no tool request. A step ID is not a call ordinal or the harness turn counter. |
| Model turn | A model turn counted by the runtime | Use the runtime's counter; do not infer it from the largest `step_id`. |
| Recorded tool request | One entry in `tool_calls` | Count rejected requests and every retry. Use a one-based `call_index` within each attempt. |
| Charged tool call | A call debited by the harness | Report the harness counter separately; some requests are rejected before charging. |

The 3,012 rows reconcile to locate 1,931, edit 97, verify 475, error/retry 275, and other 234. These are historical purpose/error categories, not an exhaustive human judgment of usefulness. In particular, the 97 entries in the historical `edit` category are not the total number of editing requests: malformed edits may be classified as `error/retry`.

The current #33 sample is different: **nine unique attempts on three tasks, 270 recorded requests, and 57 `read_file` calls**. Before boundary C, defined below, it contains 198 requests and 41 reads. Do not add these counts to the overlapping historical audit, pool H100 and L4 results, or describe all 3,012 requests as manually reviewed.

## 2. What counts as an edit attempt?

An edit attempt records an action intended to change a file, not proof that a change occurred or solved the task. Preserve the existing A/B/C boundaries so earlier comparisons remain interpretable:

| Boundary | Definition | What it does not establish |
| --- | --- | --- |
| A: first editor request | First recorded `edit_file` or `write_file` request, including rejected requests and temporary-file targets | Execution, a project-source change, or a correct patch |
| B: first accepted editor call | First editor call accepted as successful by the tool | A correct target, intended replacement, or issue resolution |
| C: first confirmed project-source write | First evidenced mutation of project source, including a shell/Python edit | That the mutation was intended or that the task was resolved |

Use **A** when reporting “first editor attempt.” Record shell/Python mutation attempts separately, including their target and result; do not silently fold them into historical A. When asking how long the agent worked before actually changing project source, use **C**, and state the boundary explicitly. Temporary scripts do not establish C.

An editor success message alone is insufficient evidence of C. Prefer a returned diff, an observed before/after content change, or subsequent source/diff evidence tied to the action. Record whether the mutation matches the intended target and replacement separately. This distinction matters because the [#38 tool audit](https://github.com/jwj1342/gemma-agent-lab/issues/38) found successful tool responses with unintended content changes. Independent verification remains the basis for the released task-resolution label.

For pre-edit counts, exclude the boundary call itself. If C is absent, use the whole trace and report `C = none`; never replace a missing boundary with zero. A compression signal at the boundary step precedes its tool result and is included in the pre-boundary signal flag.

Two examples make the distinction concrete:

- `fastapi_5624 / run-s2`: A is step 24. Steps 24–82 contain 59 identical editor requests missing `old_string`: one initial malformed request plus 58 retries. B and C are absent; the final patch is empty.
- `rich_3506 / run-s1`: A is step 11. Twelve malformed editor requests are followed by an evidenced shell source edit at step 23. B is absent, C is step 23, and independent verification resolves the task.

These are **different tasks**, not two seeds of the same FastAPI task. This corrects that example in the [#37 meeting recap](https://github.com/jwj1342/gemma-agent-lab/issues/37).

## 3. Revised rule: cross-compaction rereads are not redundant

**Policy v2: a reread that crosses a compaction signal is excluded from the call-level redundancy count.** Record it as `cross_compaction_reread`, with `redundancy_counted = False` in the CSV exports, and report it separately as **context reacquisition overhead**. This exclusion takes precedence over the previous redundant-usefulness label.

The rule recognizes that refreshing source after context compression may be needed at that point. The overhead may still be avoidable through better preservation of information or a different workflow; removing it safely requires a controlled comparison. It is a conservative annotation policy, not evidence that the model forgot the source or benefited from rereading it. Do not automatically relabel an exempted read as “proven useful” or “forgotten-information recovery.”

Apply the rule as follows:

1. Use successful `read_file` results and their actual returned lines. Reading the same filename alone does not establish rereading.
2. Compare each repeated line with its **latest prior exposure in the same source version**. Confirmed mutation resets coverage for the affected file.
3. Retain the existing compaction proxy: a decrease strictly greater than 2,500 between consecutive available numeric `prompt_tokens`. Record missing metrics; a comparison spanning missing metrics is uncertain rather than a confirmed link. None of the 13 selected signals spans a missing-metric model step.
4. A line crosses a signal when `previous_read_step < signal_step <= current_read_step`. A signal at the current step precedes its read result.
5. For this conservative call-level policy, if any repeated line crosses such a signal, exclude the whole read from the redundant-call numerator. Keep separate counts of new lines, old lines crossing a signal, and old lines refreshed after it. A mixed read must not be described as wholly repeated or wholly recovered information.
6. A later reread is not permanently exempt merely because the run compacted earlier. If the relevant lines were already refreshed after the last signal, assess the new reread against that latest exposure. Without another intervening signal, it can still be judged redundant.

If overlap or signal timing cannot be established, mark the case uncertain rather than silently counting it as redundant. Absence of a detected token drop is not proof that no context processing occurred.

This rule changes source-reread redundancy only. Malformed editing retries and repeated command probes keep their separate execution/usefulness labels. All calls still count toward request totals, and measured time/tokens remain costs. Exempted reads remain in the total-read denominator; report them separately rather than removing their cost from the analysis.

## 4. Effect on the existing reviewed sample

The following table is a policy overlay on the November 18 evidence, not a new round of human annotation. The original judgments remain available in [human-annotations.csv](human-annotations.csv).

| Task / run / step | Previous judgment | Signal relationship | Policy v2 result |
| --- | --- | --- | --- |
| `fastapi_5624 / s1 / 15` | Redundant | 21 repeated lines cross the step-13 signal | Cross-compaction reread; not counted as redundant |
| `fastapi_5624 / s2 / 20` | Redundant | 41 repeated lines cross the step-17 signal | Cross-compaction reread; not counted as redundant |
| `fastapi_5624 / s2 / 23` | Redundant | 83 repeated lines cross the step-17 signal | Cross-compaction reread; not counted as redundant |
| `fastapi_5624 / s1 / 17` | Useful confirmation | 80 old lines cross the signal; 21 were refreshed at step 15 | Exempt; retain the confirmation-purpose judgment |
| `rich_3063 / s2 / 23` | Useful confirmation | No intervening signal | Unchanged: useful confirmation |
| `rich_3506 / s1 / 33` | Redundant, post-edit | Latest exposure is step 28, with no intervening signal | Unchanged: redundant; outside the pre-C comparison |

The mixed read at `fastapi_5624 / s2 / step 17` has 70 new lines and one old line crossing a signal. It is also exempt under the call-level rule; its overall human usefulness remains unadjudicated. It is not one of the three changed redundant labels.

| Measure before C, or whole trace if C is absent | Unresolved attempts | Resolved attempts |
| --- | ---: | ---: |
| Attempts | 4 | 5 |
| Recorded requests | 119 | 79 |
| Reads | 20 | 21 |
| Wholly repeated reads | 2 | 3 |
| Reads exempted by the cross-compaction rule, including mixed reads | 3 | 2 |
| Previously reviewed redundant reads under v1 | 2 | 1 |
| Counted redundant reads under v2 among reviewed calls | **0** | **0** |
| Reviewed useful-confirmation reads, retained as a separate judgment | 0 | 2 |
| Reads without individual human usefulness adjudication | 18 | 18 |
| Reviewed redundant non-read requests, unchanged | 4 | 0 |

These dimensions overlap and must not be summed into a partition. In particular, an exempted read can retain a confirmation judgment or remain unadjudicated. Zero counted redundant reads in the reviewed pre-C subset does **not** establish that all 41 reads were necessary or that redundancy is absent across the cohort. The 36 individually unadjudicated pre-C reads remain unadjudicated.

Under v2, the five wholly repeated pre-C reads consist of four cross-compaction exemptions and one useful confirmation without a signal. The old statement that both outcome groups contain redundant pre-edit source reads must therefore be retired when reporting this sample under v2. No new resolution result or causal effect follows from this policy change.

## 5. Evidence, schema, and revision status

The draft uses the frozen [nine-attempt report](reading-review.md), [read evidence](read-evidence.csv), [edit boundaries](edit-boundaries.csv), and [source manifest](evidence-manifest.json), plus the historical [failure-call-audit-r1 release](https://github.com/jwj1342/gemma-agent-lab-data/releases/tag/failure-call-audit-r1). The current private review is [data PR #2](https://github.com/jwj1342/gemma-agent-lab-data/pull/2).

Local checks for this revision reconciled the historical 3,012 call rows and 108 attempt rows; matched all 36 selected source-file hashes; recounted 270 requests from the nine raw traces; and recomputed the latest-exposure signal links for all 57 reads. The policy changes exactly the three redundant labels listed above. No model, original command, or verifier was replayed.

The report, derived call/read tables, grouped counts, progress comment, manifest and verification record have been updated together. The original `human-annotations.csv` is unchanged. In the call/read tables, `human_usefulness`, its rationale and review status retain the historical v1 judgment; new `redundancy_policy_version`, `redundancy_assessment`, `redundancy_counted` and `context_reacquisition_overhead` fields carry v2. A blank counting field means unadjudicated, not false. Run/group summaries explicitly separate `historical_human_redundant_reads_v1` from `counted_redundant_reads_v2`. [policy-revisions.csv](policy-revisions.csv) lists the three affected calls. The manifest links the prior commit and artifact hashes. This is an owner-approved methodology revision awaiting peer review, not a new experiment. The historical 108-attempt audit cannot be retrospectively relabeled from these nine attempts.

## Short response for Issue #33 / #36

The historical 3,012 total counts recorded tool requests across 108 failed attempts, including rejected requests and retries; it does not count model steps or harness-charged calls. Our matched #33 sample separately contains nine attempts and 270 requests.

For editing, A is the first editor request, B the first accepted editor call, and C the first confirmed project-source write, including shell edits. We use C for the main pre-edit comparison and keep A for comparison with earlier reports. A source mutation, an intended modification, and independent resolution are separate outcomes.

I have revised my annotation policy: cross-compaction rereads are excluded from the redundancy count and reported as context reacquisition overhead, using the existing token-drop proxy and each line's latest same-version exposure. This changes three reviewed pre-C reads from redundant to exempt, leaving zero counted redundant reads among the reviewed pre-C calls in either outcome group. It does not prove forgetting or usefulness, and the 36 other pre-C reads remain individually unadjudicated. The unchanged malformed-edit loops remain a separate recovery issue. This is a policy revision, not evidence of a new performance gain.
