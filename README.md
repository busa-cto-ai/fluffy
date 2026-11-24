# Fluffy

Fluffy is an owned PyTorch policy for duplex speech with asynchronous document retrieval. The current **0.3 pre-training pilot** encodes each complete READ with a pretrained bidirectional Transformer and supplies token-level keys and values to the causal speech policy. [Model and run instructions](src/fluffy/README.md) · [Tensor architecture](docs/fluffy/tensor-architecture.md) · [Project plan](plan.md)

| Directory | Contents |
| --- | --- |
| [src/](src/fluffy) | Policy, codec, training, checkpoints and streaming runtime |
| [docs/](docs/fluffy/README.md) | Engineering handbook and version history |
| [experiments/](experiments/fluffy) | Pilot dimensions and [research runs](experiments/README.md) |
| [datasets/](datasets/fluffy) | Catalog and synthetic trajectory for the wiring checks |
| [evals/](evals/fluffy) | Numerical references, async replay checks and measured results |

For guidance on committing datasets, checkpoints and reference fixtures, see [Which artifacts belong in Git?](docs/fluffy/processes.md#which-artifacts-belong-in-git).

Run the architecture audit from the repository root in a Python 3.12 environment.

```bash
export PYTHONPATH="$PWD/src"
python -m pip install -r requirements.txt
python -m fluffy.evidence
python -m evals.fluffy.check --pilot
```

Git tags identify earlier models. Use `git tag --list 'fluffy-v*'` to list baselines and `git rev-parse HEAD` to record the exact revision used for a run. [Release history](docs/fluffy/README.md#release-history)
