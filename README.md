# Fluffy

Fluffy is an owned PyTorch policy for duplex speech with asynchronous document retrieval. The **pre-training pilot** encodes each complete READ with a pretrained bidirectional Transformer and supplies token-level keys and values to the causal speech policy. [Model and run instructions](src/README.md) · [Tensor architecture](docs/architecture.md) · [Project plan](plan.md)

| Directory | Contents |
| --- | --- |
| [src/](src) | Policy, codec, training, streaming runtime and [model presets](src/presets) |
| [docs/](docs/README.md) | Engineering handbook and version history |
| [experiments/](experiments/README.md) | Phase A and B research runs, fixtures and measured results |
| [datasets/](datasets) | Catalog and synthetic trajectory for the wiring checks |
| [evals/](evals) | Numerical references, async replay checks and measured results |

For local data and run directories, see [working directories](docs/processes.md#working-directories). For tracked fixtures, see [Which artifacts belong in Git?](docs/processes.md#which-artifacts-belong-in-git).

Run the architecture audit from the repository root in a Python 3.12 environment.

```bash
python -m pip install -r requirements.txt
python -m src.evidence
python -m evals.check --pilot
```

Git tags identify earlier models. Use `git tag --list 'fluffy-v*'` to list baselines and `git rev-parse HEAD` to record the exact revision used for a run. [Release history](docs/README.md#release-history)
