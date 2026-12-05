# Matched rereading and compaction review for Issue #33

Owner: liaodid. Original human decisions: 2026-11-18. Policy v2 approved by the owner: 2026-11-25. Requested peer reviewer: Sholpan1no.
Status: revised comparison for peer review; remaining per-call proposals are not exhaustively human adjudicated.

Policy v2 excludes cross-compaction rereads from the redundancy count and records them separately as **context reacquisition overhead**. Such reads may be necessary given the available context while remaining candidates for workflow optimization. Among five wholly repeated pre-source-edit reads, four are exempt under this rule and one is useful confirmation without an intervening signal. Three historical redundant judgments are now excluded from counting; their original annotations remain preserved. The traces establish timing and repeated source ranges, but not which information the model actually lost or whether every exempted read was useful.

See [the unified definitions and revision report](issue36-definitions.md) for the response to #36, precise counting rules, changed calls, and the distinction between local necessity and potentially avoidable workflow cost.

## Scope and provenance

This follows [Issue #33](https://github.com/jwj1342/gemma-agent-lab/issues/33) and the maintainer's [data handoff and requested first comparison](https://github.com/jwj1342/gemma-agent-lab/issues/33#issuecomment-6891807883).

- Nine unique attempts: `rich_3063`, `fastapi_5624`, and `rich_3506`, each in `run-s0/s1/s2`; four unresolved and five resolved.
- The six possible within-task success/failure contrasts share trajectories. They are not six independent observations. The tasks were selected for qualitative contrast, not population estimation.
- The [eight-seed release](https://github.com/jwj1342/gemma-agent-lab-data/releases/tag/budgetfit-eight-seeds-20261115) supplies the original traces and independent outcomes. Its s0-s2 runs duplicate r4; they are counted once. The full release has 232 attempts on 29 tasks, but this annotation covers only the approved nine.
- The matched r4 settings use the same agent, task inputs and evaluation protocol: H100 TP1, a four-minute scaled budget, 28 charged tool calls, temperature 0.2, top-p 0.95, maximum output 8192 and thinking budget 4096. Sampling differs by run. Rejected requests can increase recorded requests without consuming the charged tool-call count.
- The [original ten-case report](https://github.com/jwj1342/gemma-agent-lab-data/blob/ff9857358d7138b77273c48bcec35b467d714032/experiments/issue14-rereading-review/reading-review.md) remains a separate historical L4 analysis. C2/C3 auxiliary successes and the original ten failures are not pooled with these H100 attempts.
- This pass reads existing artifacts only. It performs no model inference or verifier replay. Released independent resolution is distinct from runtime completion and agent-local test results.

## Definitions and review coverage

**Novelty** measures returned `read_file` line ranges within the same source version. A wholly previous range contains no newly exposed lines; a mixed range contains both old and new lines. This is a read-file exposure measure, not a complete model of information obtained from searches, commands or the actual prompt. Confirmed file mutations reset the relevant source-version coverage. Line counts use the actual returned content, so `rich_3063/s2` step 23 contributes lines 50-67 despite metadata ending at 68.

**Historical usefulness** is the original v1 human judgment: confirmation means useful checking; redundant means judged unnecessary under that review. These judgments remain in `human_usefulness` and in the unchanged `human-annotations.csv`. They are historical evidence, not the current redundancy numerator.

**Policy v2 redundancy** applies the compaction exemption first: any repeated line crossing a supported signal since its latest same-version exposure makes the read `cross_compaction_reread`, with `redundancy_counted = False`. Other reviewed redundant calls remain counted; other reviewed useful calls are not counted. Blank `redundancy_counted` means unadjudicated, not false. Mixed reads retain their old/new line counts. Exemption does not establish utility, remove resource costs, or remove a read from the total-read denominator. Original utility judgments and the current counting policy are separate fields.

**Execution** records whether the tool request ran or failed. An exception can be a valid bug reproduction; malformed requests are not successful source reads. The two reviewed valid reproductions are kept separate from utility judgments.

**Compaction signal** means a decrease strictly greater than 2,500 between consecutive available numeric `prompt_tokens`. Missing metrics are skipped and recorded in signal detection; a link spanning missing-metric model steps is uncertain and cannot alone establish an exemption. A signal at a step precedes that step's tool result. All 13 selected signals agree with the released event table, and none bridges a missing-metric LLM step. For repeated source lines, the comparison uses each line's latest same-version read, avoiding attributing already refreshed lines to an older drop.

**Forgotten information is not established.** The model's actual per-turn input and summary contents were not reconstructed. Crossing a token drop is a proxy observation, not proof that information was removed, forgotten or causally responsible for a reread.

Three edit boundaries are retained in [edit-boundaries.csv](edit-boundaries.csv): A, first `edit_file`/`write_file` request including rejected requests and temporary scripts; B, first accepted editor call; and C, first confirmed project-source mutation, including an evidenced shell edit. The main table uses C, excludes the first successful write itself, and uses the whole trace when no source write exists. The official A boundary is retained for sensitivity; counts under A and C must not be mixed. A token drop at the boundary step is included because it precedes that tool call; this includes the step-11 drop at the first editor request in `rich_3506/s1`.

There are 270 recorded tool requests, including 57 reads. Before C there are 198 requests and 41 reads. The owner supplied 11 scoped utility judgments and two execution-only judgments; this does not human-validate all 270 proposed labels. All five wholly repeated pre-source-edit reads have utility judgments. The other 36 pre-source-edit reads comprise 32 new-range reads and four mixed-range reads whose usefulness has not been individually adjudicated.

## First failures-versus-successes table

Counts below are descriptive. Utility counts cover only explicitly reviewed calls; zero means no reviewed instance in that cell, not proof that the behavior is absent. The rows are separate dimensions and must not be summed into a partition.

| Measure before first confirmed source write (C) | Failures | Successes |
| --- | ---: | ---: |
| Unique attempts | 4 | 5 |
| Recorded tool requests | 119 | 79 |
| Successful `read_file` calls | 20 | 21 |
| Wholly previous-range reads | 2 | 3 |
| Mixed old/new-range reads | 4 | 0 |
| New-range reads | 14 | 18 |
| Reads with any old lines crossing a token drop since their latest exposure | 3 | 2 |
| Forgotten-information reads | Not established | Not established |
| Human-reviewed useful confirmation reads | 0 | 2 |
| Historical v1 human-reviewed redundant reads | 2 | 1 |
| Counted redundant reads under v2 among reviewed calls | 0 | 0 |
| Context reacquisition reads exempted under v2, including mixed reads | 3 | 2 |
| Reads without an individual human utility judgment | 18 | 18 |
| Human-reviewed redundant non-read requests | 4 | 0 |
| Malformed `read_file` requests | 0 | 0 |
| Malformed `edit_file` requests missing `old_string` | 59 | 12 |
| Attempts with a token-drop signal before C / whole trace if no C | 2/4 | 3/5 |
| Attempts with a token-drop signal before A / whole trace if no A | 1/4 | 2/5 |

Under v2, the five wholly previous-range reads split into four cross-compaction exemptions (two unresolved, two resolved) and one useful confirmation without a signal (`rich_3063/s2` step 23). One additional mixed read is exempt because one old line crosses a signal; its other 70 lines are new and its human utility remains unadjudicated. The old pre-edit redundant counts of 2/1 are retained only as v1 history. Zero counted redundant reads under v2 applies to the reviewed subset, not all 41 pre-edit reads. These observations do not identify a reliable failure classifier or estimate a compaction effect.

## First edits and outcomes

Call numbers below are one-based recorded tool requests, not charged-call counters. Step IDs are the original trace IDs. A rejected edit request is not a source change. `None` means no confirmed source mutation.

| Task / run | Independent outcome | First editor request A (step) | First source write C (call / step) | Token-drop steps | Runtime qualification |
| --- | --- | ---: | --- | --- | --- |
| rich_3063 / s0 | Unresolved | 16 | None | 22 | Empty patch |
| rich_3063 / s1 | Resolved | 7 | 9 / 11 | 17, 29 | Agent timed out; exported patch resolved |
| rich_3063 / s2 | Resolved | 24 | 22 / 24 | 27 | Resolved |
| fastapi_5624 / s0 | Resolved | 10 | 14 / 16 | 15 | Resolved |
| fastapi_5624 / s1 | Resolved | 20 | 18 / 20 | 13, 26 | Agent timed out; exported patch resolved |
| fastapi_5624 / s2 | Unresolved | 24 | None | 17, 46 | 80-turn limit; empty patch |
| rich_3506 / s0 | Unresolved | 6 | 4 / 6 | 11, 13 | Agent timeout; nonempty patch |
| rich_3506 / s1 | Resolved | 11 | 21 / 23 (shell) | 11 | Recovered from malformed editor requests |
| rich_3506 / s2 | Unresolved | 9 | 7 / 9 | 13 | Independent tests failed despite 24 local tests passing |

For example, `fastapi_5624/s0` has a rejected temporary-file write at step 10, a token drop at 15 and its first source write at 16. It is negative under A and positive under C. `rich_3506/s1` mutates source through `sed` at step 23, supported by later source/diff observations; there is no accepted editor-tool call. These are boundary differences, not contradictory results.

## Evidence examples, historical judgments, and v2 counting

### rich_3063: repeated probing without an edit versus useful targeted confirmation

Failure s0 repeats command probes at steps 14, 20 and 29; the owner now explicitly judges all three redundant. The respective preceding identical requests are steps 7, 18 and 25. None of these pairs crosses a token-drop signal. After the sole drop at step 22, there are no further `read_file` calls. This failure does not demonstrate compaction-driven source rereading crowding out editing.

Success s1 has a human-accepted bug reproduction at step 10 and edits at step 11; both token drops occur later. Success s2 rereads the escape function at step 23 for precise editing, without a preceding token-drop signal, and edits at 24. This is the clearest useful-confirmation counterexample to treating all old-range reads as waste. Post-edit recovery in s1/s2 is retained in the evidence tables but excluded from the main pre-edit comparison.

### fastapi_5624: similar token-drop timing, different utility and execution outcomes

Success s1 rereads lines 240-260 at step 15 after the step-13 drop. The November 18 owner judgment was **redundant**, superseding the earlier conditional branch-confirmation interpretation. Under the November 25 policy v2, this read is **cross-compaction and excluded from redundancy counting**, while retaining that historical judgment. At step 17 it rereads lines 200-300: 80 old lines cross the drop, but 21 were refreshed at step 15. The owner retains **confirmation**, describing its purpose as checking whether a modification occurred. No intervening source write was observed; the judgment describes checking intent, not an actual modification.

Failure s2 rereads 41 old lines at step 20 and 83 old lines at step 23 after the step-17 drop. The original v1 judgments were **redundant** for both after reviewing that timing. Policy v2 excludes both from the redundancy count as cross-compaction rereads. The step-17 read itself is predominantly new information (70 new lines, one old boundary line); step 18 adds 40 new lines and repeats one already refreshed boundary line. Neither mixed read should be counted wholesale as lost-information recovery.

At step 24, s2 expresses a list-copy plan but begins 59 identical malformed edit requests, steps 24-82, missing `old_string`. That is one initial failure plus 58 retries. The second drop at step 46 occurs after the loop began and cannot explain its onset. The run hits the 80-turn limit with no patch. This is a visible argument-recovery failure alongside cross-compaction rereading; their separate causal contributions are not estimated. The read exemption does not change the malformed-edit counts.

Success s0 crosses a drop before the useful reproduction at step 15 and source edit at 16, without an intervening source reread. Success therefore cannot be credited to rereading recovery in this case.

### rich_3506: retaining a plan and recovering execution despite a drop

Success s1 has a token drop at step 11, yet its message still expresses the `pos = 0` plan. It then makes 12 identical malformed editor requests at steps 11-22 and succeeds in changing source through a shell command at 23. There is no `read_file` call between the drop and that source edit. This supports the narrow observation that a plan remains expressible after the drop and the run eventually resolves; it does not establish the full contents of the retained context or success through rereading.

The owner retains the post-edit step-25 line-number check as useful. Step 33 changes from necessary confirmation to **unnecessary confirmation**, mapped to redundant usefulness while retaining confirmation intent. There is no new drop or confirmed write between its latest preceding read at 28 and this read. Both post-edit judgments stay outside the primary table.

Failure s2 repeats a probe at steps 7-8 without a token drop; the final owner judgment strengthens suspected redundancy to **redundant**. It edits at step 9 and passes 24 local tests before the step-13 drop, but independent verification fails. Failure s0 also edits before its drops. These two failures do not support a pre-edit-compaction explanation, and early edits or passing local tests are not sufficient evidence of resolution.

## Interpretation and remaining work

This revised comparison answers the maintainer's request for examples and a failures-versus-successes table, and the linked definitions answer #36. Reread novelty, historical human utility, token-drop timing, current redundancy counting and execution recovery remain distinct. Under v2 there are no counted redundant reads in the reviewed pre-edit subset of either outcome group; this supersedes the earlier pre-edit redundancy comparison. A resolved run still has a reviewed redundant post-edit read without an intervening signal. Useful confirmation can occur without a drop, and a drop can precede a successful edit without rereading recovery. These observations do not test an intervention.

Sholpan's review should check the v2 exemption on the five fully repeated pre-edit reads, the three changes listed in [policy-revisions.csv](policy-revisions.csv), and the separation of historical utility from current counting. Cross-compaction rereading remains a potential workflow cost; proving that it can be safely avoided requires a controlled intervention. Remaining work is to adjudicate the four mixed-range reads if utility is needed for every overlapping read, and to review the remaining per-call proposals before claiming exhaustive annotation. Broader task/seed coverage would be needed before estimating general failure/success rates. No result here validates a prompt change or training route.

## Files

- [human-annotations.csv](human-annotations.csv): unchanged v1 record of 11 utility decisions and two execution-only decisions, with prior labels and source question identifiers.
- [policy-revisions.csv](policy-revisions.csv): the three v1 redundant reads excluded under the owner-approved v2 policy.
- [issue36-definitions.md](issue36-definitions.md): counting units, edit boundaries, revised policy and its effects.
- [call-evidence.csv](call-evidence.csv): all 270 requests, original proposals and human-judgment scope, trace hashes, and explicit v2 counting fields. Historical `human_usefulness` and rationale fields are preserved.
- [read-evidence.csv](read-evidence.csv): all 57 reads, source-version range novelty, latest-exposure token-drop links and v2 counting fields. `utility_status` continues to describe the original human review; an exemption is not a new utility judgment.
- [run-summary.csv](run-summary.csv), [group-summary.csv](group-summary.csv): per-run and grouped counts with explicit denominators.
- [compaction-events.csv](compaction-events.csv), [edit-boundaries.csv](edit-boundaries.csv): 13 events and all three edit boundaries for nine attempts.
- [evidence-manifest.json](evidence-manifest.json): release-relative source hashes, annotation-input hashes and analysis conventions.
- [verification.json](verification.json): checks performed on this package.
- [verify-package.py](verify-package.py): read-only CPU verification against the released source bundle; run with `--source-root /path/to/gemma-agent-lab-budgetfit-eight-seeds`. Use `--write-verification` only when deliberately refreshing the verification record.
- [issue33-progress-comment.md](issue33-progress-comment.md): English revision notice and response to the maintainer, prepared for publication with this revision.
