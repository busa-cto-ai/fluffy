# Fluffy engineering handbook

**Current release · 0.3.** READ passages and retained excerpts use full-context pretrained BERT self-attention. The causal voice reads every published body token through gated cross-attention. [Tensor contract](architecture.md) · [Matched comparison](../src/README.md)

## Fluffy 0.1 baseline

**Source release.** The standalone directory includes the PyTorch policy, fixtures, checkpointing and replay. Release and run instructions (`git show fluffy-v0.1-source:src/fluffy/0.1/README.md`) · Policy (`git show fluffy-v0.1-source:src/fluffy/0.1/fluffy/model.py`) · Training (`git show fluffy-v0.1-source:src/fluffy/0.1/fluffy/train.py`) · Streaming (`git show fluffy-v0.1-source:src/fluffy/0.1/fluffy/stream.py`)

Fluffy 0.1 is the first versioned engineering baseline for the owned speech policy. It captures **Phase B, before training**. The next learning milestone is B1: intelligible speech on unseen requests. The research specification has its own version, v0.2. [Project plan](../plan.md) · [Research specification](../Retargetable_Speech_Native_Tool_Models_Consolidated_v0.2.md)

| Topic | What to find here |
| --- | --- |
| [Current model architecture](architecture.md) | Layer dimensions, both speech and tool output paths, and the two v0.3 tensor diagrams |
| [Architecture history and design rationale](architecture-history.md) | The §3 modules, evidence read placement, model budget and open design decisions |
| [SEARCH and READ protocol](tool-protocol.md) | What commands encode, which returned text each branch can see, and how to test source selection |
| [Training](training.md) | Initialization, data splits, objectives and the sequence of learning experiments |
| [Inference](inference.md) | The 80 ms audio tick, worker handoff, interruption handling and replay entry point |
| [Evaluation](evaluation.md) | Reproducible checks, measured results and criteria for a live trial |
| [Processes](processes.md) | Where to put a change, record a run and tag a baseline |

## Release history

The current checkout contains one implementation. Inspect an earlier release with the Git commands below or open it separately with `git worktree add --detach ../fluffy-previous <tag>`. Historical paths are relative to the selected Git tree.

| Tag | Engineering baseline | Evidence |
| --- | --- | --- |
| `fluffy-v0.3` | Pretrained bidirectional passage self-attention, token-level K/V and matched GRU comparison. | [Numerical and runtime audit](../evals/evidence-01/report.json) · [Paired PCM diagnostic](../evals/evidence-01/panel-smoke.json) |
| `fluffy-v0.2` | Recurrent speech state, standing role and retained sources, asynchronous packed K/V and directory pointers. | Numerical and runtime audit (`git show fluffy-v0.2:src/fluffy/0.2/evals/context-01/report.json`) · Frozen codec replay (`git show fluffy-v0.2:src/fluffy/0.2/evals/audio-01/report.json`) |
| `fluffy-v0.1-source` | Standalone source layout with bundled datasets, retrieval and evals. | Isolated verification (`git show fluffy-v0.1-source:src/fluffy/0.1/evals/portable-01/report.json`) |
| `fluffy-v0.1` | Owned PyTorch policy, frozen Mimi, asynchronous read-only tools and source-aware evidence keys. Zero optimizer steps on this policy. | [14 structural checks](../experiments/phase_b/remote_policy/results/source-keys-01/report.json) · [Verified transfer bundle and digest](../experiments/phase_b/remote_policy/results/source-keys-kit/verification.json) |
