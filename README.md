# Fluffy

Fluffy B4 is an interruptible English speech-to-speech research demo. A spoken question triggers `SEARCH`, a learned pointer selects a handbook entry for `READ`, and the speech model uses the retrieved passage to answer aloud. The microphone stays open during retrieval and playback. [Feasibility study](Fluffy_Feasibility_Study.md) · [Architecture and results](experiments/phase_b/b4_retrieval/README.md)

[Listen to the recorded demo](https://busa-cto-ai.github.io/fluffy/) · [Read the illustrated paper](https://busa-cto-ai.github.io/editorial/fluffy/) · [Get the fitted weights](https://huggingface.co/natbusa/fluffy-b4-handbook-v1)

## Try the B4 demo

On Linux or WSL with a CUDA GPU, use Python 3.12 and the verified `b4-handbook-v1` weight bundle. The setup guide covers installation, checksum verification and the local server. [Restore the weights](models/README.md#download-the-b4-release) · [Launch the demo](models/README.md#guided-b4-handbook-demo)

Choose **Standard handbook**, then say one of the questions as written or use **Run recorded question**.

- What time does the office open?
- Where do I go to collect my badge?
- What color light should I follow?

Keep the microphone on, switch to **Updated handbook** and repeat the light question. The answer changes from red to blue. Switch to **Empty handbook** to hear “I do not know.” The guided demo covers these three topics. Open-ended wording can produce a missed or incorrect lookup.

## Repository

| Directory | Contents |
| --- | --- |
| [src/](src) | Policy, codec, training, streaming runtime and [model presets](src/presets) |
| [models/](models/README.md) | Versioned inference manifests and how to prepare, verify and restore the weights |
| [docs/](docs/README.md) | Engineering handbook and version history |
| [experiments/](experiments/README.md) | Phase A and B research runs, fixtures and measured results |
| [datasets/](datasets/README.md) | Source inventory, reviewed English examples, dataset splits and admission records |
| [evals/](evals) | Shared admission, numerical and replay checks. Each experiment keeps its behavioral scorecards alongside its recipe. |

Training checkpoints live under `runs/<run-id>/`. Verified inference bundles live under `models/weights/`. The archived scaling appendix describes the separate receptionist experiments and their limits. [Storage conventions](docs/processes.md#working-directories) · [Archived scaling study](archived/Fluffy_Scaling_Study.md) · [Project plan](plan.md)

Run the architecture audit from the repository root in a Python 3.12 environment.

```bash
python -m pip install -r requirements.txt
python -m src.evidence
python -m evals.check --pilot
```

Git tags identify earlier models. Use `git tag --list 'fluffy-v*'` to list baselines and `git rev-parse HEAD` to record the exact revision used for a run. [Release history](docs/README.md#release-history)

## Regenerate the paper

With Pandoc, GNU Make, Node.js 20+, and the Latin Modern OpenType fonts installed (`fonts-lmodern` on Debian or Ubuntu), run these commands. Edit the title, author list, affiliations and publication date in the manuscript’s YAML front matter. Re-run `make fluffy-paper` after editing the manuscript or figures, and commit the PDF with its source. [Markdown manuscript](Fluffy_Feasibility_Study.md) · [PDF](Fluffy_Feasibility_Study.pdf)

```bash
npm ci --ignore-scripts
npx playwright install chromium --only-shell
make fluffy-paper
```

## License

Fluffy’s original code, documentation and fitted checkpoints are available under MIT. Frozen pretrained models and external datasets retain their upstream licenses. [MIT license](LICENSE) · [Model credits](models/README.md#download-the-b4-release) · [Dataset sources](datasets/README.md)
