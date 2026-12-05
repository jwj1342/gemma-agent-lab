<div align="center">

# 🛠️ Gemma Agent Lab

**Teaching Gemma 4 to fix real GitHub issues · research, submissions and retrospective**

Experiments, tooling and lessons from our five-person team in the Kaggle Gemma 4 Developer Agent competition.

[![Kaggle competition](https://img.shields.io/badge/Kaggle-Competition-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/gemma-4-developer-agent)
[![Best private score](https://img.shields.io/badge/Best%20private%20score-0.17-E76F51?style=flat-square&logo=kaggle&logoColor=white)](docs/experiments/2026-12-05-final-results.md)
[![Retrospective slides](https://img.shields.io/badge/Slides-Retrospective-B5483B?style=flat-square&logo=adobeacrobatreader&logoColor=white)](https://github.com/jwj1342/gemma-agent-lab/releases/tag/retrospective-2026-12)
<br>
[![Repository checks](https://img.shields.io/github/actions/workflow/status/jwj1342/gemma-agent-lab/ci.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=checks)](https://github.com/jwj1342/gemma-agent-lab/actions/workflows/ci.yml)
[![Repository map](https://img.shields.io/badge/Docs-Repository%20map-40513B?style=flat-square&logo=readthedocs&logoColor=white)](docs/repository-map.md)
[![Data archive](https://img.shields.io/badge/Data-Archive-946B2D?style=flat-square&logo=github&logoColor=white)](data/gemma-agent-lab-data/README.md)

[Retrospective](#retrospective) · [Results](#verified-results) · [Documentation](#documentation)

</div>

---

## 🧭 About

**[Gemma 4 Developer Agent](https://www.kaggle.com/competitions/gemma-4-developer-agent)** asked teams to make Gemma 4 fix real GitHub issues. The agent reads an issue and the repository at the buggy commit, works inside a fixed host harness with a small tool budget, and submits one patch that hidden tests then grade. Each submission ran about 120 tasks in a single 12-hour run on four L4 GPUs.

This repository is our team's research workspace and post-competition archive: the tooling to package and evaluate agents, a report for every route we tried, all fifteen submissions, and the data behind them.

> **The competition closed on December 2, 2026.** Our best submission, the edit-early prompt rule of October 19, scored **0.17** on the private leaderboard. The final ranking counted 0.13 from our two final picks (rank 3,152 of 7,142 teams), with 0.18 on the public half. The [final results](docs/experiments/2026-12-05-final-results.md) list all fifteen submissions, and the [retrospective slides](https://github.com/jwj1342/gemma-agent-lab/releases/tag/retrospective-2026-12) tell the whole story.

<a id="retrospective"></a>

## 🎞️ Post-competition retrospective

Our 25-slide retrospective tells the whole story, from what the competition asked for to how every submission scored.

<p align="center">
  <a href="https://github.com/jwj1342/gemma-agent-lab/releases/download/retrospective-2026-12/gemma4-agent-retrospective.pdf"><img src="https://github.com/jwj1342/gemma-agent-lab/releases/download/retrospective-2026-12/retrospective-preview.png" alt="The whole story on one page: best private score 0.17, ranked score 0.13, top score 0.34, fifteen submissions, five routes" width="720"></a>
</p>

<p align="center"><b><a href="https://github.com/jwj1342/gemma-agent-lab/releases/download/retrospective-2026-12/gemma4-agent-retrospective.pdf">Download the slides (PDF)</a></b> · <a href="https://github.com/jwj1342/gemma-agent-lab/releases/tag/retrospective-2026-12">Release page</a> · <a href="docs/experiments/2026-12-05-final-results.md">Scores for all fifteen submissions</a></p>

| Part | What it covers |
| :--- | :--- |
| Background | What a language model does, how an agent wraps it, and four ways to change an agent's behaviour |
| The competition | Task and submission inputs and outputs, the 12-hour limit, and the final public and private leaderboards |
| What we tried | The two-month timeline, the team, and five routes from LoRA training to evaluation |
| What we submitted | All fifteen submissions with public and private scores, and the small-model entry |

## 🔬 Research routes

| Route | What we changed | What we saw |
| :--- | :--- | :--- |
| LoRA training | Adapters trained on public, verified, repaired and synthetic repair trajectories | Training loss fell, but solved tasks did not rise, and adapters ran slower |
| Prompt rules | One rule added to, or removed from, the system prompt | Added rules fixed their target failure without adding solved tasks; the edit-early rule held 0.17 on both halves |
| Budgets and sampling | Tool calls, thinking budget, temperature | Similar solved counts at different runtimes, and runtime decided whether a submission scored at all |
| Structure and tools | Two-agent split, code-graph tools, skills | Same or fewer solved tasks |
| Evaluation | More seeds, trace labels, a 105-task mined set | Seed-to-seed noise of about ±1.6 tasks on our 29 development tasks |

```mermaid
flowchart LR
    A[Issue and repository] --> B[Locate relevant code]
    B --> C[Edit implementation]
    C --> D[Run focused checks]
    D --> C
    D --> E[Export patch]
    E --> F[Independent verification]
```

<a id="verified-results"></a>

## 📊 Verified results

The submitted baseline uses `gemma-4-31b-it-qat-w4a16-ct` with no LoRA. The competition row was updated on **December 5, 2026**; the other rows date from **October 9, 2026**.

| Evaluation | Result | Evidence |
| --- | --- | --- |
| Final competition result | **0.13 private score**, rank 3,152 of 7,142; 0.18 public; best private build 0.17 | [Final results](docs/experiments/2026-12-05-final-results.md) |
| First official submission | 0.12 public and 0.10 private, submission `56844353` | [Submission record](resource/manifests/competition-result.json) |
| Kaggle L4×4 smoke test | `rich_3454` resolved; **84 tests passed**, including one added regression test | [L4 run](resource/manifests/kaggle-runtime-smoke.json) |
| Independent H100 smoke test | The same public task passed compilation, offline generation, and patch verification | [H100 run](resource/manifests/hpc-smoke.json) |
| First LoRA pilot on H100 | 64 SFT updates across two phases; corrected agent completed `rich_3454` with **84 passed tests** | [Pilot report](docs/first-lora.md) |
| Fixed local development cohort | Baseline **4/11**, first LoRA **2/11**, with **11/12 control coverage**; cached controls avoid about 18 minutes of repeated checks | [Batch evaluation](docs/experiments/2026-10-09-local-evaluation.md) |

Controls reproduced the original failure (**1 failed / 82 passed**) and confirmed the reference patch (**83 passed**). On L4×4, the agent phase took **74.10 seconds**, excluding model startup; the notebook reached smoke completion in about **655 seconds**.

These smoke tests cover one public task. They do not establish full-benchmark performance, a LoRA advantage, graph utility, or compliance with the global runtime budget. See the [submission guide](docs/submission.md) and [LoRA report](docs/first-lora.md) for evidence and remaining work.

The local development cohort uses public tasks and H100 resources. Its resolution rate is separate
from the competition leaderboard; evaluating a new method still requires fresh inference and grading.

## 🗂️ Repository structure

| Path | Purpose |
| --- | --- |
| [`configs/`](configs/) | Baseline agent, experiment settings, and environment specifications |
| [`scripts/`](scripts/) | Packaging, collection, validation, and execution utilities |
| [`tests/`](tests/) | Lightweight checks for notebook preparation; no GPU required |
| [`src/`](src/) | Team implementations and future agent/training extensions |
| [`docs/`](docs/) | Competition guides, research findings, and execution plans |
| [`resource/`](resource/) | Reference snapshots, reading notes, provenance, and small evidence manifests |
| [`data/`](data/) | The [archived team data](data/gemma-agent-lab-data/README.md) and local datasets; large files excluded from Git |
| [`model/`](model/) | Local base weights and adapters; large files excluded from Git |
| [`runs/`](runs/) | Local logs, outputs, caches, and checkpoints; artifacts excluded from Git |

<a id="documentation"></a>

## 📚 Documentation

| Start with | Then explore |
| --- | --- |
| [Repository map](docs/repository-map.md) | Where each maintained file belongs and how the run paths connect |
| [CI and review](docs/ci-and-review.md) | Lightweight checks, one-person review, and branch-protection status |
| [Kaggle runtime](docs/kaggle-runtime.md) | Prepare and run our agent without local data or a local GPU |
| [Competition overview](docs/overview.md) | Task, scoring, submission contract, and constraints |
| [Data guide](docs/data.md) | Schemas, snapshots, graph inputs, and label separation |
| [Participation](docs/participation.md) | Kaggle setup, compute quota, and team access |
| [Research report](docs/competition-research.md) | Findings from official material and public approaches |
| [Resource index](resource/README.md) | Official pages, 112 notebook reviews, discussions, models, and leaderboard snapshot |
| [Submission guide](docs/submission.md) | Packaging, validation, official upload, and result tracking |
| [Training plan](docs/training-plan.md) | Proposed SFT/LoRA work, compatibility checks, and prerequisites |
| [First LoRA](docs/first-lora.md) | SWE-smith trajectories, grounded graph demonstrations, SFT, recovery, and evaluation gates |
| [Prompt and context adaptation](docs/prompt-route.md) | Research, zero-update candidates, and controlled ablations |
| [Local evaluation](docs/local-evaluation.md) | Frozen public cohorts, batch inference, cached controls, and method comparisons |
| [Trillium runtime](docs/cluster-runtime.md) | Optional cluster-specific environment and execution instructions |

The [32-page kickoff presentation](https://www.overleaf.com/project/6ac31a4a617496d875323ad8) introduces coding agents, the competition, research directions, and team workflows. It is maintained separately in Overleaf and is excluded from this repository.

## 🙌 Thanks

Thanks to everyone who spent these two months on the competition together:

**[@jwj1342](https://github.com/jwj1342)** · **[@KaltistEsperanta](https://github.com/KaltistEsperanta)** · **[@shizongniji](https://github.com/shizongniji)** · **[@liaodid](https://github.com/liaodid)** · **[@Sholpan1no](https://github.com/Sholpan1no)**

LoRA training and evaluation tooling, prompt and tool audits, trace reviews, and fifteen submissions: every route we tried, and every question we chased down together, is recorded here.

## Sources and attribution

The reference collection dates to **October 4–5, 2026**. Rules, rankings, packages, and quotas may change; check current official guidance before running new experiments. Public notebook reviews are static analysis, not independent reproductions of every author's claims.

Team-authored documentation and navigation use English. Original third-party sources, quoted metadata, and names retain their source language and attribution. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for licensing boundaries and asset provenance. No repository-wide open-source license has been selected for the team's original work.
