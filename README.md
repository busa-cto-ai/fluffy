# Fluffy

Fluffy is an owned PyTorch policy for duplex speech with asynchronous document retrieval. The current **0.3 pre-training pilot** encodes each complete READ with a pretrained bidirectional Transformer and supplies token-level keys and values to the causal speech policy. [Standalone release](src/fluffy/0.3/README.md) · [Tensor architecture](src/fluffy/0.3/docs/architecture.md) · [Project plan](plan.md)

| Directory | Contents |
| --- | --- |
| [src/](src/fluffy/0.3/) | Policy, codec, training, checkpoints and streaming runtime |
| [docs/](docs/fluffy/README.md) | Engineering handbook and version history |
| [experiments/](experiments/fluffy/0.3/) | Pilot dimensions and [research runs](experiments/README.md) |
| [datasets/](datasets/fluffy/0.3/) | Catalog and synthetic trajectory for the wiring checks |
| [evals/](evals/fluffy/0.3/) | Numerical references, async replay checks and measured results |

For guidance on committing datasets, checkpoints and reference fixtures, see [Which artifacts belong in Git?](docs/fluffy/processes.md#which-artifacts-belong-in-git).

Run the architecture audit from the versioned directory in a Python 3.12 environment.

```bash
cd src/fluffy/0.3
python -m pip install -r requirements.txt
python -m fluffy.evidence
python -m evals.check --pilot
```

The [0.1 release](src/fluffy/0.1/README.md) contains the earlier two-ID tool baseline and its held-out panel.
