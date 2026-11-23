# Fluffy 0.2 source release

For the first substantial fit, use the staged trainer and compare 84M and 275M at matched audio exposure. [Corpus budgets, stage commands, checkpointing and scaling criteria](docs/scaling.md)

Phase B, before training. This directory contains the owned PyTorch model, session runtime, trainer, fixture, preset and executable architecture audit. The pilot has **83,967,366 trainable parameters** plus **79,308,609 frozen Mimi parameters**. No optimizer step was taken for the audit. [Architecture and tensor dimensions](docs/architecture.md)

## Validate offline

From this directory use Python 3.12 and the pinned PyTorch environment. The first check includes the full 12-layer preset, an independent FP64 tensor reference, all 256 document addresses, context lifetime tests, CPU BF16 backward and a zero-step checkpoint round trip. The optional audio check needs the pinned Mimi weights locally or download access on first use.

```bash
python -m pip install -r requirements.txt
python -m evals.check --pilot
python -m pip install -r requirements-audio.txt
HF_HUB_OFFLINE=1 python -m evals.audio
```

The shipped 36-tick fixture uses synthetic integer codec tracks. Use it to check wiring. It contains search descriptions, two candidate documents, multiple sections, explicit retention, role change and semantic correction. The waveform check separately exercises real codec operations. [Structural results](evals/context-01/report.json) · [PCM results](evals/audio-01/report.json) · [Fixture generator and event schema](fluffy/fixtures.py)

## Prepare data, train remotely and replay

A manifest is JSONL with a unique session ID, two synchronized 24 kHz mono PCM16 WAV paths, half-open speech intervals in ticks, an authorized pack, role, actions and timestamped events. READ targets carry the originating search generation, source, version and section. Record the first visible context per tick in `visible` when encoding lags backend completion. Use `backpressure` ticks for slots occupied by superseded workers. [Dataset preparation](fluffy/prepare.py) · [Local pack](datasets/catalog.json)

```bash
python -m fluffy.prepare dialogues.jsonl --out datasets/paired --device cuda
python -m fluffy.train --data datasets/paired --steps 4 --device cuda --out results/gpu-smoke
python -m fluffy.train --data datasets/paired --steps 8 --device cuda --out results/gpu-smoke --resume
python -m fluffy.replay input.wav --checkpoint results/gpu-smoke/last.pt --device cuda --out results/replay
```

The trainer normalizes activity and operation loss over all ticks, codec loss over voiced frames and argument losses over eligible calls. Within a SEARCH event, the query loss averages the supervised bytes and EOS. A READ annotation that points to a missing source or stale generation fails compilation so the dataset author can review the miss. It carries dialogue and attention state between truncated gradient chunks. Snapshots contain the weights, optimizer, completed step, codec identity, config, shuffle seed and dataset digest. [Trainer](fluffy/train.py) · [Checkpointing](fluffy/checkpoint.py)

The next learning gate is intelligible no-tool speech on unseen speakers and wording. Follow it with interruption during actual output, supplied evidence swaps, then learned asynchronous selection. Keep the original recording and all its fact variants in the same split. The CPU waveform report gives a timing baseline for a remote GPU trial.
