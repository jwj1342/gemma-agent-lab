# Final competition results

The competition closed on 2026-12-02 at 23:59 UTC. Scores below were read from the Kaggle API on
2026-12-05. The machine-readable record is
[competition-final-20261205.json](../../resource/manifests/competition-final-20261205.json).

## Leaderboard

| Board | Our score | Our rank | Teams | Top score |
| --- | ---: | ---: | ---: | ---: |
| Private (final ranking) | **0.13** | **3,152** | 7,142 | 0.34, then 0.22 |
| Public | 0.18 | 1,191 | 7,142 | 0.25 |

The private half was harder for most teams: 34% of teams scored 0.18 or more on the public half,
and 4% did so on the private half. The final private score is the best private score among the two
selected submissions.

## All fifteen submissions

| Date | Build | Ref | Public | Private |
| --- | --- | --- | ---: | ---: |
| Oct 5 | Starter-style baseline, no LoRA | `56844353` | 0.12 | 0.10 |
| Oct 9 | Verified repair v1 | `57006816` | 0.12 | 0.12 |
| Oct 11 | Verified repair v2 | `57067045` | 0.10 | 0.12 |
| Oct 16 | Budget-fit, unchanged | `57257117` | **0.18** | 0.13 |
| Oct 17 | Budget-fit, temperature 1.0 | `57287116` | 0.17 | 0.08 |
| Oct 18 | Budget-fit, 50 tool calls | `57329720` | over 12 hours | over 12 hours |
| Oct 19 | Budget-fit, edit-early rule (C2) | `57384210` | 0.17 | **0.17** |
| Oct 20 | C2 plus a search limit (C3) | `57416899` | 0.13 | 0.13 |
| Oct 22 | Public budget-fit v5, unchanged | `57511336` | no score | no score |
| Oct 23 | Budget-fit, thinking budget 2048 | `57551619` | 0.15 | 0.13 |
| Nov 3 | Budget-fit with a full-data LoRA adapter | `57941565` | over 12 hours | over 12 hours |
| Nov 27 | Observation checkpoint | `59015502` | 0.13 | 0.13 |
| Nov 29 | Issue pinned in the system prompt | `59092606` | 0.15 | 0.15 |
| Nov 30 | Pinned issue plus thinking budget 1024 | `59161110` | 0.13 | 0.13 |
| Dec 1 | Small-model entry on E4B | `59218733` | 0.05 | 0.03 |

## Further reading

- Retrospective slides: [release `retrospective-2026-12`](https://github.com/jwj1342/gemma-agent-lab/releases/tag/retrospective-2026-12)
- Team retrospective and discussion: issue #44
