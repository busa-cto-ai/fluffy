# Fluffy

Fluffy is an owned PyTorch policy for duplex speech with asynchronous document retrieval. The current **0.2 pre-training pilot** maintains conversation history, standing role and domain context, retained references and temporary search/read results. [Standalone release](src/fluffy/0.2/README.md) · [Tensor architecture](src/fluffy/0.2/docs/architecture.md) · [Project plan](plan.md)

| Directory | Contents |
| --- | --- |
| [src/](src/fluffy/0.2/) | Policy, codec, training, checkpoints and streaming runtime |
| [docs/](docs/fluffy/README.md) | Engineering handbook and version history |
| [experiments/](experiments/fluffy/0.2/) | Pilot dimensions and [research runs](experiments/README.md) |
| [datasets/](datasets/fluffy/0.2/) | Catalog and synthetic trajectory for the wiring checks |
| [evals/](evals/fluffy/0.2/) | Numerical references, async replay checks and measured results |

Run the architecture audit from the versioned directory in a Python environment with PyTorch.

```bash
cd src/fluffy/0.2
python -m evals.check --pilot
```

The [0.1 release](src/fluffy/0.1/README.md) contains the earlier two-ID tool baseline and its held-out panel.
