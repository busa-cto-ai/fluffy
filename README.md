# Fluffy

Fluffy studies interruptible speech with asynchronous document retrieval. The modular B4 baseline can hear a question, select a handbook entry and speak a supported fact. A separate shared Transformer trained on no-tool speech is available for scaling experiments. [Feasibility study](Fluffy_Feasibility_Study.md) · [Receptionist scaling appendix](Fluffy_Scaling_Study.md) · [Guided B4 demo](models/README.md#guided-b4-handbook-demo) · [Live receptionist test](models/README.md#live-test-of-the-speech-conditioned-receptionist) · [Model and run instructions](src/README.md) · [Project plan](plan.md)

| Directory | Contents |
| --- | --- |
| [src/](src) | Policy, codec, training, streaming runtime and [model presets](src/presets) |
| [models/](models/README.md) | Versioned inference manifests and how to prepare, verify and restore the weights |
| [docs/](docs/README.md) | Engineering handbook and version history |
| [experiments/](experiments/README.md) | Phase A and B research runs, fixtures and measured results |
| [datasets/](datasets/README.md) | Source inventory, reviewed English examples, dataset splits and admission records |
| [evals/](evals) | Shared admission, numerical and replay checks. Each experiment keeps its behavioral scorecards alongside its recipe. |

Training checkpoints live under `runs/<run-id>/`. Verified inference bundles live under `models/weights/`, including `b4-handbook-v1/` and the current receptionist development candidate, `receptionist-candidate-05/`. [Storage conventions](docs/processes.md#working-directories) · [Receptionist study](experiments/scaling/receptionist/README.md)

Run the architecture audit from the repository root in a Python 3.12 environment.

```bash
python -m pip install -r requirements.txt
python -m src.evidence
python -m evals.check --pilot
```

Git tags identify earlier models. Use `git tag --list 'fluffy-v*'` to list baselines and `git rev-parse HEAD` to record the exact revision used for a run. [Release history](docs/README.md#release-history)
