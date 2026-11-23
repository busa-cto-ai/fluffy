# Fluffy 0.1 source release

Run every command below from this directory. It contains the owned PyTorch policy, data loaders, synthetic fixtures, validating retrieval runtime, trainer, checkpoint code and evaluation programs. **Phase B, pre-training** is the status of this baseline. The pilot has 83.2M trainable parameters plus frozen Mimi. [Architecture](docs/architecture.md) · [Training approach](docs/training.md) · [Inference](docs/inference.md) · [Evaluation](docs/evaluation.md)

| Component | Implementation or input |
| --- | --- |
| Causal Transformer, speech decoder and gated evidence read | [fluffy/model.py](fluffy/model.py) |
| Streaming session and async query worker | [fluffy/stream.py](fluffy/stream.py) |
| Validated SEARCH and READ | [fluffy/retrieval.py](fluffy/retrieval.py) · [Logistics pack](datasets/logistics-v1.json) |
| Dataset generation, encoding and causal target construction | [demo.py](fluffy/demo.py) · [prepare.py](fluffy/prepare.py) · [trajectory.py](fluffy/trajectory.py) |
| Training and snapshots | [train.py](fluffy/train.py) · [checkpoint.py](fluffy/checkpoint.py) · [Pilot config](experiments/pilot.json) |
| WAV inference | [replay.py](fluffy/replay.py) · [Frozen codec loader](fluffy/codec.py) |
| Checks and paired evidence scoring | [evals/check.py](evals/check.py) · [evals/score_pair.py](evals/score_pair.py) |

## Set up and validate

Use Python 3.12. Install the pinned PyTorch version for your CPU or CUDA environment. The included codec shards support the following offline checks. The first checks causality and streaming. The second scores recorded answers with matching, swapped and disabled evidence. The third replays delayed retrieval across a correction.

```bash
python -m pip install -r requirements.txt
python -m evals.check
python -m evals.score_pair --untrained-smoke --data datasets/heldout --pair early late
python -m fluffy.retrieval correction
```

## Train and resume on the GPU machine

Use the four-session fixture for a pipeline smoke test. Reserve the five held-out sessions for evaluation. For a substantive fit, prepare separate training trajectories with diverse speakers, no-search turns and interruptions. [Training manifest](datasets/fixture/index.json) · [Held-out manifest](datasets/heldout/index.json)

```bash
python -m fluffy.train --data datasets/fixture --device cuda --steps 4 \
  --save-every 2 --out results/gpu-smoke
python -m fluffy.train --data datasets/fixture --device cuda --steps 8 \
  --save-every 2 --out results/gpu-smoke --resume
python -m evals.score_pair --data datasets/heldout --pair early late \
  --checkpoint results/gpu-smoke/last.pt --device cuda
```

The trainer writes run settings to `run.json` and atomically replaces the rolling snapshot `last.pt`. Each snapshot contains the policy, optimizer, completed step, model configuration, codec identity, dataset index digest and sampling settings. Resume with the same inputs and a higher target step. Copy a completed snapshot if you need to retain a particular evaluation step.

## Prepare audio and replay speech

Waveform preparation and inference also need the audio dependencies and frozen Mimi weights. The loader names the exact Hugging Face revision and weight file. First use needs download access or a populated local Hugging Face cache. Fixture synthesis uses FFmpeg built with Flite and the two bundled Alloy recordings. The held-out user voice is AWB and the synthesized assistant voice is SLT.

```bash
python -m pip install -r requirements-audio.txt
python -m fluffy.demo --out work/wavs
python -m fluffy.prepare work/wavs/manifest.jsonl --device cpu --out work/codes
python -m fluffy.replay work/wavs/repair-user.wav --checkpoint results/gpu-smoke/last.pt \
  --device cuda --paced --revision-tick 24
```

Replay writes a waveform and timing report under `results/`. Use `--untrained-smoke` in place of `--checkpoint PATH` to test the waveform path with the small random policy. The correction tick is harness-supplied. Live microphone interruption and intelligible grounded speech remain evaluation milestones.

## Record and transfer a run

Keep measured reports under a named run in `results/`. Record the source revision, dataset digest, checkpoint step, device and command with any reported score. The bundled reference reports live in `evals/`. From the project Git repository, export the release with `git archive --format=tar.gz --output=fluffy-0.1.tar.gz fluffy-v0.1-source:src/fluffy/0.1`. Extract it on the target machine and run the setup commands above. [Isolated release verification](evals/portable-01/report.json)
