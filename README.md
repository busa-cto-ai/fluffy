# Fluffy

Fluffy 0.1 is a PyTorch speech policy with a streaming audio loop and asynchronous read-only retrieval. The versioned directory can be copied to a training machine on its own. Start with the model and follow one frame through the session. [Source release](src/fluffy/0.1/README.md) · [model.py](src/fluffy/0.1/fluffy/model.py) · [stream.py](src/fluffy/0.1/fluffy/stream.py)

| Directory | Contents |
| --- | --- |
| [src/](src/fluffy/0.1/) | Versioned implementation, including training, checkpoints, codec and inference |
| [docs/](docs/fluffy/README.md) | Engineering handbook and version history |
| [experiments/](experiments/README.md) | Research runs and the [0.1 pilot preset](experiments/fluffy/0.1/pilot.json) |
| [datasets/](datasets/fluffy/0.1/) | Four wiring sessions, five evaluation sessions, voice fixtures and the retrieval pack |
| [evals/](evals/fluffy/0.1/) | Executable checks, paired evidence scoring and reference results |

The versioned entries under `datasets/`, `evals/` and `experiments/` link to the files shipped in the release. Run the architecture check from the repository root in a Python environment with PyTorch.

```bash
cd src/fluffy/0.1
python -m evals.check
```
