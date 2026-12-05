<div align="center">

# 🛠️ Gemma Agent Lab

**Teaching Gemma 4 to fix real GitHub issues · research, submissions and retrospective**

Experiments, tooling and lessons from our five-person team in the Kaggle Gemma 4 Developer Agent competition.

[![Kaggle competition](https://img.shields.io/badge/Kaggle-Competition-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/gemma-4-developer-agent)
[![Final result](https://img.shields.io/badge/Private%20LB-0.13%20%C2%B7%20rank%203%2C152-E76F51?style=flat-square&logo=kaggle&logoColor=white)](docs/experiments/2026-12-05-final-results.md)
[![Retrospective slides](https://img.shields.io/badge/Slides-Retrospective-B5483B?style=flat-square&logo=adobeacrobatreader&logoColor=white)](https://github.com/jwj1342/gemma-agent-lab/releases/tag/retrospective-2026-12)
<br>
[![Repository checks](https://img.shields.io/github/actions/workflow/status/jwj1342/gemma-agent-lab/ci.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=checks)](https://github.com/jwj1342/gemma-agent-lab/actions/workflows/ci.yml)
[![Repository map](https://img.shields.io/badge/Docs-Repository%20map-40513B?style=flat-square&logo=readthedocs&logoColor=white)](docs/repository-map.md)
[![Data archive](https://img.shields.io/badge/Data-Archive-946B2D?style=flat-square&logo=github&logoColor=white)](data/gemma-agent-lab-data/README.md)

[Getting started](#getting-started) · [Results](#verified-results) · [Documentation](#documentation) · [Contributing](CONTRIBUTING.md)

</div>

---

## 🧭 About

**[Gemma 4 Developer Agent](https://www.kaggle.com/competitions/gemma-4-developer-agent)** asked teams to make Gemma 4 fix real GitHub issues. The agent reads an issue and the repository at the buggy commit, works inside a fixed host harness with a small tool budget, and submits one patch that hidden tests then grade. Each submission ran about 120 tasks in a single 12-hour run on four L4 GPUs.

This repository is our team's research workspace and post-competition archive: the tooling to package and evaluate agents, a report for every route we tried, all fifteen submissions, and the data behind them.

> **The competition closed on December 2, 2026.** Our final private score was **0.13** (rank 3,152 of 7,142 teams), with 0.18 on the public half. The [final results](docs/experiments/2026-12-05-final-results.md) list all fifteen submissions, and the [retrospective slides](https://github.com/jwj1342/gemma-agent-lab/releases/tag/retrospective-2026-12) tell the whole story.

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

<a id="getting-started"></a>

## 🚀 Getting started

**New to the workspace?** Use the [repository map](docs/repository-map.md) to find files and the
[Kaggle walkthrough](docs/kaggle-runtime.md) to run our baseline with your own account.
For repeated method comparisons on our prepared H100 environment, use the
[local evaluation guide](docs/local-evaluation.md): fixed cohorts, one model startup per batch,
cached environment controls, resumable results, and paired reports.

You can begin on a regular laptop. The packaging check below uses only Python 3.10+ and its standard library; GPU experiments can run in a Kaggle notebook.

### 1. Clone the workspace

Clone with GitHub CLI, or with plain Git from the same URL:

```bash
gh repo clone jwj1342/gemma-agent-lab
cd gemma-agent-lab
```

### 2. Check the baseline package

```bash
python3 scripts/build_submission.py \
  --agent-dir configs/baseline \
  --output runs/local-packaging/submission.zip
```

This creates a reproducible ZIP and a file-hash manifest. It does not run a model or upload a competition submission.

### 3. Run your first agent experiment

Generate a private Kaggle notebook from the team's baseline. Replace the owner with your Kaggle username:

```bash
python3 scripts/prepare_kaggle_runtime.py \
  --owner YOUR_KAGGLE_USERNAME --slug gemma4-first-smoke \
  --agent-dir configs/baseline --task-id rich_3454 \
  --output runs/first-kaggle-smoke/notebook
```

This prepares files locally using only Python's standard library. The notebook reads data and weights
from Kaggle Inputs when it runs. Follow the [Kaggle walkthrough](docs/kaggle-runtime.md) to check
quota, launch L4×4, and inspect results. The [official starter](https://www.kaggle.com/code/ryanholbrook/getting-started-gemma-4-developer-agent)
is also available for a browser-first introduction.

For a first contribution, open an Issue with a small hypothesis, make one change on a branch, and compare it against the baseline. The [contribution guide](CONTRIBUTING.md) explains the PR workflow and experiment records.

If an official dependency update stops notebook preparation, see the
[wheelhouse update guide](docs/wheelhouse-updates.md). Known snapshots are accepted
automatically; `--wheelhouse-mode record` enables a documented exploratory update.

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

## 🤝 Reproducibility and collaboration

- **Keep comparisons explicit.** Record code/configuration revisions, task splits, model/data versions, seeds, resources, timing, and measured outcomes.
- **Separate inputs from answers.** Reference patches and validation labels stay outside agent inference inputs.
- **Share compact evidence.** Commit reports and manifests; keep datasets, weights, full logs, checkpoints, and credentials in their appropriate private storage.
- **Review changes together.** Use feature branches, [Issues](https://github.com/jwj1342/gemma-agent-lab/issues), and [pull requests](https://github.com/jwj1342/gemma-agent-lab/pulls). Coordinate official submissions across the team.

A clone does not include model weights, competition archives, local environments, or historical run outputs. Existing Trillium paths refer to the maintainer's workspace, `/scratch/jwj/kaggle_gemma4_agent`; other accounts need their own setup. GitHub access, Kaggle team membership, and cluster permissions are independent.

## 🙌 Thanks

Thanks to everyone who spent these two months on the competition together:

**[@jwj1342](https://github.com/jwj1342)** · **[@KaltistEsperanta](https://github.com/KaltistEsperanta)** · **[@shizongniji](https://github.com/shizongniji)** · **[@liaodid](https://github.com/liaodid)** · **[@Sholpan1no](https://github.com/Sholpan1no)**

LoRA training and evaluation tooling, prompt and tool audits, trace reviews, and fifteen submissions: every route we tried, and every question we chased down together, is recorded here.

## Sources and attribution

The reference collection dates to **October 4–5, 2026**. Rules, rankings, packages, and quotas may change; check current official guidance before running new experiments. Public notebook reviews are static analysis, not independent reproductions of every author's claims.

Team-authored documentation and navigation use English. Original third-party sources, quoted metadata, and names retain their source language and attribution. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for licensing boundaries and asset provenance. No repository-wide open-source license has been selected for the team's original work.
