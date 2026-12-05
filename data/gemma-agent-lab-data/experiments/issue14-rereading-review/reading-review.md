# Issue #14: human review of repeated inspection in ten failed trajectories

Reviewer: liaodid. Analysis preparation, translation, and artifact checks: Codex-assisted.
Updated: November 10, 2026. Status: ten-case qualitative review complete; quantitative labeling and teammate agreement remain pending.
Distribution: team-only, in `gemma-agent-lab-data`. Do not redistribute task-derived annotations.

## Summary and answers to the maintainer

This report integrates four previously reviewed cases and six additional cases from
`kaggle-l4-r5/budgetfit`. Liaodid confirmed the six additional cases and supplied written
judgments. The report preserves uncertainty in those judgments and separates actual tool
behavior from agent intent and proposed interventions. It supersedes the earlier four-case
version of this report. The ten cases are a purposive sample of failures, not a random sample.
The earlier historical five-case review also included `rich_4079`, which is outside this
focused ten-case report; do not add overlapping historical reviews as independent samples.

**Where does the failure budget go?** The existing corrected audit of 108 failed attempts
contains 3,012 recorded invocations: locate 1,931 (64.1%), edit 97, verify 475,
error/retry 275, and other 234. These historical totals are unchanged and are not ten-case
human-validated rereading statistics. The present review shows that locate includes
new discovery, fragmented reading, useful confirmation, and redundant inspection.
Consequently, the 64.1% locate share cannot be interpreted as a waste rate.

**Is inspection new discovery or rereading?** Both occur. Adjacent reads may expose entirely
new source, while changed requests may return exactly the same content. Some unchanged
reads have a reviewer-supported confirmation purpose. Repeated content and unnecessary
action must be measured separately. The case tables below provide concrete distinctions;
no exhaustive per-call novelty rate has been computed.

**What should be changed or tested?** Candidate interventions are to consolidate contiguous
reads of one function, require a changed request after actionable tool feedback, and move
from a concrete source-supported hypothesis to an edit and a discriminating test before
budget exhaustion. Preserve useful confirmation and checks of shared-code risks. These are
review-derived hypotheses, not validated fixes or evidence of improved resolution.

**Are missing `old_string` arguments caused by long thinking or output truncation?**
The malformed-call token counts are not consistently near the configured output cap.
This does not support a simple cap-hit explanation, but missing finish reasons and raw
pre-parser model outputs prevent a causal diagnosis. See the dedicated token analysis.

**Can exit code zero be counted as a clean verification?** No. In `rich_3468`, stderr still
contains `BrokenPipeError`. The agent saw and interpreted it; that interpretation does not
establish acceptable behavior. Record status, stdout, stderr, and what the probe actually tested.

**Is a success contrast complete?** No. The earlier 18-success call-category audit does not
supply novelty/usefulness labels under this working scheme. Apply the same definitions to
selected successes before claiming that rereading distinguishes failure from normal repair.

No original command, verifier, model, or GPU experiment was replayed. Released outcomes
remain unresolved for all ten cases. This review neither changes the 108-attempt totals nor
completes the original SFT masking, tokenizer, provenance, and official-tool replay tasks.

## Evidence, units, and alignment with PR #29

Sources: private releases [kaggle-l4-r5](https://github.com/jwj1342/gemma-agent-lab-data/releases/tag/kaggle-l4-r5)
and [failure-call-audit-r1](https://github.com/jwj1342/gemma-agent-lab-data/releases/tag/failure-call-audit-r1).
The [four-case manifest](audit-manifest.json) and [six-case evidence](six-case-evidence.en.json)
retain source hashes and selected comparisons. Their historical preparation/review status
is preserved; the [integration manifest](integrated-review-manifest.json) records the present
human review and document identities. Machine-prepared comparison entries are not silently
converted into exhaustive human annotations.

Step numbers refer to original `step_id`, not charged-call ordinals. Recorded invocations
include rejected requests; harness-debited counts are reported separately. Compare actual
returned source and results, not only requested ranges. Changing budget warnings are excluded
from payload comparisons. A budget-rejected read exposes no source. Text resembling a tool
call in an agent message is not an executed call.

| Dimension | Working labels and decision rule |
| --- | --- |
| Information | New source/result; repeated content; mixed old/new; changed post-edit result; unknown. Use actual returned ranges and content. |
| Usefulness | Necessary confirmation; suspected redundancy; uncertain. A repeated result alone does not establish waste. |
| Execution | Successful return; error; budget rejection; intent only. Record accepted editor actions separately from shell-write candidates. |

These are proposed review dimensions, not an approved PR #29 taxonomy. For its conservative
unchanged-check proxy, require identical command and returned stdout/stderr/status with no
intervening accepted edit or confirmed shell write. For example, added bytecode-match stderr
in `rich_3471` breaks strict observation equality despite unchanged source hits.

PR #29's semantic mechanism labels (`no_decisive_source_exposure`, `diagnosis_unresolved`,
`recognized_not_applied`, `wrong_or_incomplete_patch`, `verification_or_completion`,
`insufficient_evidence`) answer a different question. Do not infer them directly from novelty
labels, an empty patch, or a budget flag. A source-supported recognized-but-unapplied label
needs exact reasoning and observation excerpts and semantic review. This report does not
populate those labels or independently recompute reference-patch exposure. In particular,
its ten failures cannot supply the primary endpoint denominator across all valid paired
successes and failures.

## Four previously reviewed cases

### fastapi_15800: repeated content with different inspection intentions

Steps 9–19 located `APIRouter` and inspected route-registration methods. This establishes
exposure to relevant implementation information, not a complete diagnosis.

| Steps | Artifact evidence | Liaodid's judgment |
| --- | --- | --- |
| 7 → 20 | Both return `applications.py` lines 1–150 with identical source content. Step 20 explicitly seeks the initialization of `self.router`, a different question from the original inspection for `mount`. The initialization is subsequently located at line 983. | Retain as purposeful confirmation rather than automatically calling it waste. A distinct question can justify another inspection, although this particular range did not reach the initialization. |
| 8 → 23 | Both return `routing.py` lines 1–150 with identical source content. Step 23 returns to inspecting `APIRouter` after locating `self.router`. | Consider useful in the broader inspection sequence. This is a reviewer assessment; the message does not establish why the already seen opening range was required. |
| 9 → 24; 10 → 25 | The class-location command and the subsequent lines 1723–1800 read respectively repeat the same requests and results, without an intervening source edit. | Consider redundant: the location and class excerpt were already available, with no sufficiently distinct purpose identified in this review. |
| 12 → 29 | The command again locates `add_api_route` at line 2135. Step 29 abandons an ineffective search strategy and returns to this known entry point. | Uncertain whether the recovery lookup should count as avoidable waste. |

Step 27 requests lines 1800–2100 but receives only 1800–1949. Line 1800 overlaps an
earlier read; lines 1801–1949 are newly returned source. Treating the entire call as
repetition would overstate redundant inspection.

The first edit attempt occurs at step 31 and is rejected with `BudgetExceeded`; both
submissions are empty. The evidence supports delayed action blocked by the call cap.
It does not establish that skipping the reviewed calls would have produced a correct fix.

### rich_3063: intended recovery often fails to change the actual request

| Steps | Artifact evidence | Review interpretation |
| --- | --- | --- |
| 4 → 5 → 6 | Step 5 intends to continue the file but supplies `start_line"`; it receives the same opening 150 lines as step 4. Step 6 corrects the parameter and reads lines 151–246. | Accidental repeated content followed by successful request correction. |
| 14 → 15 | Step 15 says a parenthesis was missing, but the actual command and error feedback are identical to step 14. | Correction to the working notes: this is an attempted correction, not a changed request. |
| 18 → 20, 27; 13 → 28 | The corresponding probe commands and outputs repeat without a successful intervening source edit. | Liaodid identifies steps 20, 27, and 28 as adding no new observed result. |
| 29 → 30, 32 | The received editor arguments remain identical and omit a separate `old_string`, despite messages promising to supply it. | Liaodid identifies 30 and 32 as repeated failures without new information. |
| 31 | The focused read of lines 150–170 repeats source already returned across steps 4 and 6; its stated purpose is to obtain exact replacement text. | Liaodid records no new source information. Whether this recovery read was useful is a separate question. |
| 39 → 42 | Both submissions return an empty patch; the intervening recovery attempts do not establish a source change. | Liaodid identifies 42 as adding no new result. |
| 41 → 44 | The same `sed` command is retried, and both requests are rejected by `BudgetExceeded`. | Liaodid identifies 44 as adding no new result. Neither command was executed. |

The request-change correction above is deliberately narrower than the reviewer's utility
judgments: the recorded command bytes establish that step 15 did not change, regardless
of the message's correction intent. The source review's statement that steps 6 and 15
both changed the request is therefore normalized to “6 changed; 15 intended to change.”

The final patch is empty and the session times out after approximately eight minutes.
Received arguments establish missing `old_string`; they do not establish where it was lost.

### rich_3278: unchanged failed requests, then a real correction

Steps 13–19 submit seven identical editor requests with no separate `old_string` and an
unexpected `(?` key. Liaodid confirms that these are repeated parameter failures. At
step 20 the request actually changes: it includes an independent `old_string`, removes
the unexpected key, and the tool accepts one replacement.

Steps 8 and 21 use the same reproduction command on different source states. Before
the edit, the returned representation retains the private escape sequences; afterward
it returns `HelloWorld!`. This supplies new post-edit evidence and is not equivalent to
unchanged retries before the edit. It still does not establish complete repair success.

Step 25 rereads lines 20–60 to investigate the decoded return type. The class definition
is subsequently located at line 119. Liaodid leaves the usefulness of this read uncertain;
post-edit timing alone does not prove that it inspected the changed line, which was in
the regular expression above this range.

A nonempty patch is submitted, but the released outcome remains unresolved. The exact
independent failing assertion is unavailable in the inspected artifacts.

### rich_3468: confirmation has an explicit purpose, but its necessity remains uncertain

Steps 5–8 expand the initial source inspection upward to find the local `write` binding
and containing method. They return new context, with overlap at boundaries. Step 8
contains both newly read lines 1950–1999 and previously read lines 2000–2030.

Step 19 corrects indentation introduced by the accepted edit at step 18. The reviewer's
note that it contributes new context is represented more precisely as an accepted
recovery edit that changes source state; it is not a source-reading call.

| Steps | Artifact evidence | Liaodid's judgment |
| --- | --- | --- |
| 17 → 20 | The reproduction command is identical, but follows accepted edits. Both exit with code 0; the full traceback disappears while exit-time `BrokenPipeError` stderr remains. | A confirmation attempt with an observed result change. The reviewer does not conclude whether this particular rerun was necessary. |
| 23 → 24 | Same command and output, no intervening edit. Step 24 explicitly seeks to resolve a perceived line-number discrepancy between `grep` and `read_file`. | There is a concrete confirmation purpose; do not describe it as purposeless repetition. |
| 21 → 25 | The second read narrows the already returned modified-source range to lines 2060–2080, checking whether `flush` is inside the exception handler. | Confirmation of structure, without a new source range. |

The agent explicitly notices the residual stderr at step 21 and interprets it as Python
shutdown cleanup. The evidence therefore does not support saying that the agent never
saw stderr. Its interpretation is not independent proof that the residual behavior is
acceptable. The submitted patch remains unresolved in the release summary; the remaining
stderr cannot be named as the sole independent failure cause from these artifacts.

## Six additional human-reviewed cases

All six have valid controls and unresolved released outcomes. Times are released agent times.

| Task | Recorded calls | Harness calls | Time (s) | First accepted source edit | Final patch bytes |
| --- | ---: | ---: | ---: | --- | ---: |
| fastapi_5624 | 30 | 28 | 170.28 | None | 0 |
| fastapi_14306 | 31 | 28 | 288.30 | None observed | 0 |
| fastapi_9425 | 32 | 28 | 224.80 | None | 0 |
| rich_4076 | 29 | 28 | 280.43 | call 27 / step 31 | 451 |
| rich_3471 | 26 | 25 | 347.14 | call 23 / step 25 | 759 |
| rich_3506 | 9 | 9 | 480.00 | None | 0 |

### fastapi_5624: fragmented discovery rather than repeated reading

| Steps | Original and later behavior | Human assessment and qualification |
| --- | --- | --- |
| 10–14 | Five consecutive, nonoverlapping reads obtain about 81 lines of the same `Security` function. Each contributes new source. | Liaodid recommends consolidating the reads because the purpose is to inspect one complete function. This is a call-efficiency opportunity, not repeated-content evidence. |
| 23 → 29 | The later read continues `get_dependant` from lines 230–260 to 261–300. | New discovery despite the message describing another look. |
| 20, 29 → 30 | Search returns six already exposed `use_security_scopes` lines, consolidating two locations. | Liaodid leaves the need for this cross-location confirmation uncertain. |
| 20 → 31; 32 | Step 31 requests an already read subset but is rejected; step 32's first edit is also rejected. | No returned source or applied edit. |

The reviewer proposes consolidating the five reads to preserve action capacity. Mechanically,
one read covering that range could reduce requests, but whether later execution or task
resolution would improve is a counterfactual requiring a controlled run. The proposed
list-copy change was never executed or validated.

### fastapi_14306: useful rereading and an unconfirmed shell modification

| Steps | Original and later behavior | Human assessment and qualification |
| --- | --- | --- |
| 4 → 27; 5 → 28 | Identical requests return the two already seen portions of the exception definitions, without an intervening confirmed edit. | Liaodid considers the rereading necessary. Preserve that utility judgment alongside repeated-content labels. |
| 7 → 26 | Different search expressions return the same exception locations. | Request difference alone is not evidence of new information. |
| 17, 18 → 25 | The later signature excerpt is already covered by the earlier reads together. | Liaodid recommends combining or advancing the signature check. |
| 30 → 32 | A complex batch-writing shell command returns a Bash syntax error; a changed recovery command is budget-rejected. | Two write candidates, no confirmed successful source edit. Liaodid remains uncertain about the modification attempts. |

Steps 31 and 33 submit empty patches. The retained artifacts establish no final diff;
they do not justify inferring every intermediate filesystem state from the shell error alone.
The review supports simplifying write/recovery execution, while preserving the reviewer's
assessment that the definition rereads served a purpose.

### fastapi_9425: a concrete hypothesis followed by more inspection

| Steps | Original and later behavior | Human assessment and qualification |
| --- | --- | --- |
| 5 → 6 | A search changes tool but again finds no match. | Different search strategy, not an identical-command retry. |
| 16 → 17 → 18 | Two probes fail on escaping/syntax; a simpler print probe then distinguishes `None` from `NoneType`. | Actual recovery and new behavioral evidence appear at step 18. |
| 11 → 24; 13 → 26 | Later source reads mix old and new ranges. Step 24 returns 31 previously read and 20 new lines. | Liaodid recommends deferring or possibly omitting steps 24 and 26, editing the step-22 proposal first and evaluating it afterward. |
| 29 → 30 | Search scope expands from one file to the repository; both return no match. | Scope differs even though the result is unchanged. |
| 31 → 33 | Identical edit requests are both budget-rejected; steps 32 and 34 submit empty patches. | Neither proposed change executes. |

The proposed action point is after step 22. Further inspection concerned shared helper use,
so deferring it has an unmeasured regression risk. The evidence supports testing a different
sequence; it does not establish that all later inspection was unnecessary or the proposed
patch would have resolved the task.

### rich_4076: malformed reads and probe recovery consume action capacity

| Steps | Original and later behavior | Human assessment and qualification |
| --- | --- | --- |
| 6 → 7, 19 | Malformed `start_line"` keys make intended continuation reads return the original 1–150 lines. | Liaodid assigns these to error/retry: unintended repeated content, not deliberate confirmation. |
| 7 → 8; 19 → 20 | Corrected keys return new intended ranges. | Record successful recovery separately from the failed request. |
| 12 → 21 | Lines 851–950 mix 27 new lines with 73 already returned lines. | Mixed novelty. |
| 16 → 18 | Step 16 contains only call-like text; step 18 has a real read invocation. | Intent is not execution. |
| 24–30 | Different probe expressions attempt to handle escaping; some fail on syntax, others execute. | Liaodid sees no clear probes to merge, but judges the repeated errors and recovery a substantial consumption of calls. |
| 31 → 32 | An accepted edit is followed by `Pretty()` failing because `_object` is missing. | The reviewer was uncertain whether this tested the target; the observed constructor error prevents the intended rendering check. |

The 451-byte patch remains unresolved. The choice of `Pretty` as the repair target is still
an agent hypothesis. Improving request formation and probe validity is a more specific
candidate than forbidding all repeated tests.

### rich_3471: repeated lookup and a self-selected repair target

| Steps | Original and later behavior | Human assessment and qualification |
| --- | --- | --- |
| 3 → 16 | Same search and source hits, but later stderr adds a bytecode-match notice. | Not a strictly unchanged observation under PR #29. |
| 9 → 22; 10 → 23 | Location search and caller excerpt repeat identically without a confirmed intervening edit. | Liaodid considers these unnecessary revisits in this sequence. Absence of an edit is evidence here, not a general rule forbidding confirmation. |
| 12 → 24 | Both test `None`, but the initial `Text` object and command differ; both return the same TypeError. | Liaodid finds no important new boundary information in the empty-Text variation. |
| 24 → 26 | Same command before and after the accepted step-25 edit changes from TypeError to successful return. | New post-edit evidence for the chosen example, not proof of issue resolution. |

The original input contract expects an iterable; the inspected issue description does not
establish that accepting `None` is the requested fix. The reviewer supplied no additional
evidence resolving that uncertainty. The nonempty 759-byte patch remains unresolved.
A reminder after step 26 still reports four calls available; do not claim that call exhaustion
prevented all further validation. The recorded flow does not include a complete relevant test run.

### rich_3506: time exhaustion with only nine calls

| Steps | Original and later behavior | Human assessment and qualification |
| --- | --- | --- |
| 5 → 6 | Identical command and result test ordinary character `A` at cut 0; no intervening edit. | Liaodid is uncertain whether renewed reasoning justified executing the same example again. Strict repetition is observable; unnecessary waste is not conclusively judged. |
| 8 → 9 | Adjacent, previously unseen test-file ranges. | New discovery, not rereading. |
| 10 | A public-API emoji/cut-1 probe returns a different boundary result. | A genuinely different behavioral probe. Liaodid recommends moving earlier to discriminating inputs or existing tests. |

Steps 5, 6, and 10 record 4,162, 4,162, and 4,146 completion tokens. Event gaps 4→5,
5→6, and 9→10 total approximately 356.16 seconds. These are event intervals, not isolated
thinking-time measurements. Repeated source quotation and hand simulation inside messages
must not be counted as repeated read-tool calls. Liaodid's assessment is that diagnosis
remained in hand simulation and self-doubt, with few tests and one exact repeated test,
until time was exhausted. The run ends at approximately 480 seconds with nine calls and
no edit or submission. The evidence supports a time-limit termination, not a call-cap
termination or a proven output-truncation mechanism.

## Preliminary check of the output-limit hypothesis

The frozen budgetfit sampling file records `max_output_tokens: 8192` and
`thinking_budget: 4096`. Among editor requests missing `old_string`, the trace records:

| Task | Malformed editor requests | Recorded completion-token range |
| --- | ---: | ---: |
| rich_3063 | 19 | 129–1780 |
| rich_3278 | 7 | 117–366 |

These available counters do not show malformed calls consistently approaching the
configured output limit. This is evidence against the simple explanation that all
these failures occur at that limit; it does not rule out truncation or locate the cause.
The inspected steps have no explicit finish reason or separately reported reasoning-token
count. Effective server-side limits and the original model output before parsing have
not been reconstructed. Long-thinking causation remains unproven.

## Current coordination and remaining deliverables

Remote discussions were refreshed on November 10, 2026; no new main-branch commits were
available relative to the local checkouts. Issue #14's latest maintainer instruction remains
[November 3](https://github.com/jwj1342/gemma-agent-lab/issues/14#issuecomment-6597552834).

In [PR #29 on November 6](https://github.com/jwj1342/gemma-agent-lab/pull/29#issuecomment-6688637009),
KaltistEsperanta reports an independent reproduction of audit counts and package identities,
but questions the four-minute pilot cap and the size/task clustering of the endpoint
population. Those are reviewer concerns, not an agreed protocol revision. The comment also
notes that semantic labels remain `insufficient_evidence` defaults. This qualitative report
can inform semantic review, but cannot replace the required annotations or paired analysis.

In [PR #16 on November 6](https://github.com/jwj1342/gemma-agent-lab/pull/16#issuecomment-6688633373),
KaltistEsperanta reports a repaired workspace lookup, skill invocation in 9/10 tasks, and
3/10 resolution in both skill and baseline arms. These are teammate-reported results,
not experiments reproduced here. They reinforce the need to measure execution cost and
resolution independently: a working checkpoint is not evidence of improved repairs.

| Deliverable | Status / next action |
| --- | --- |
| Ten-case qualitative comparison and human usefulness judgments | Complete for the selected evidence; ready for teammate review |
| Source identity and selected argument/result comparisons | Recorded in the two evidence files; no replay |
| Missing-argument/token-limit and zero-exit stderr follow-up | Preliminary answers documented; causes and task-level implications remain open |
| PR #29 definition agreement | Request teammate review of the proposed dimensions and unchanged-check rule |
| Exhaustive per-call novelty/usefulness table | Not complete; the 36-row six-case worksheet still has blank human fields and is not a finalized labeled dataset |
| Ten-case novelty/usefulness aggregates | Pending complete labels and an explicit denominator; do not publish a rereading percentage yet |
| Successful-run contrast | Pending; select compatible release/configuration/task cases and record remaining confounders |
| Intervention or checkpoint effectiveness | Not tested by this review; follow the agreed paired protocol and runtime gates |
| Original SFT audit requirements | Still outside this report; confirm priority with the maintainer rather than close Issue #14 |

For the next annotation pass, record case/run/source hash, original and later step IDs,
actual returned ranges, argument and observation equality, intervening confirmed writes,
novelty, utility with rationale, execution status, reviewer, and uncertainty. Retain exact
supporting excerpts privately where semantic mechanism labels require them. Define whether
a rate counts all recorded requests, successful source inspections, or strict repeated checks
before aggregating; never mix those denominators or equate requests with charged calls.

Submit this report and its compact evidence manifests to the private data repository on a
feature branch, obtain teammate review, and reference that PR in Issue #14. Do not use a
closing keyword: this is a scoped progress deliverable. The separate
[progress-comment draft](issue14-progress-comment.md) is safe for a high-level update and
contains no detailed task-derived annotations. Local Chinese working notes and the unfinished
CSV are not part of the proposed English submission.
