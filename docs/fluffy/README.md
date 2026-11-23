# Fluffy 0.1

Fluffy 0.1 is the first versioned engineering baseline for the owned speech policy. It captures **Phase B, before training**. The next learning milestone is B1: intelligible speech on unseen requests. The research specification has its own version, v0.2. [Project plan](../../plan.md) · [Research specification](../../Retargetable_Speech_Native_Tool_Models_Consolidated_v0.2.md)

| Topic | What to find here |
| --- | --- |
| [Architecture](architecture.md) | The §3 modules, evidence read placement, model budget and open design decisions |
| [Training](training.md) | Initialization, data splits, objectives and the sequence of learning experiments |
| [Inference](inference.md) | The 80 ms audio tick, worker handoff, interruption handling and replay entry point |
| [Evaluation](evaluation.md) | Reproducible checks, measured results and criteria for a live trial |
| [Processes](processes.md) | Where to put a change, record a run and tag a baseline |

## Release history

| Tag | Engineering baseline | Evidence |
| --- | --- | --- |
| `fluffy-v0.1` | Owned PyTorch policy, frozen Mimi, asynchronous read-only tools and source-aware evidence keys. Zero optimizer steps on this policy. | [14 structural checks](../../experiments/phase_b/remote_policy/results/source-keys-01/report.json) · [Verified transfer bundle and digest](../../experiments/phase_b/remote_policy/results/source-keys-kit/verification.json) |
