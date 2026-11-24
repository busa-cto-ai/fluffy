# B1 no-tool speech fit

This experiment asks whether the owned Fluffy policy can listen to a color choice, speak the chosen word and stay quiet during a listening control. The policy predicts its own audio codes at inference. Frozen Mimi encodes and decodes the waveforms.

## Prepared data

| Split | Prompt/answer sessions | Listening and silence controls | Synthesized user voices | Audio |
| --- | ---: | ---: | --- | ---: |
| Training | 8 | 3 | Flite kal, rms | 46.64 s |
| Held out | 4 | 2 | Flite awb | 26.24 s |

All replies use Flite slt. The operator confirmed that both held-out target words are clear enough for this diagnostic. [Reference review](../../../datasets/review/first-fit.json) The train and held-out sets share the two answer words and assistant voice. Each split uses its own user voices and question templates. Within a pair only the spoken choice varies during the user prefix. The question audio, response onset and total duration match. These synthetic dialogues support an overfit and generalization diagnostic on two words. Broader conversational speech requires additional data and evaluation. [Training manifest](data/paired-v1/train/manifest.jsonl) · [Held-out manifest](data/paired-v1/heldout/manifest.jsonl) · [Data audit](results/paired-v1/report.json)

## Launch on a CUDA GPU

Run the current model from the repository root. To reproduce the original 0.2 fit, use the archived B1 kit with its bundled instructions and source. Use Python 3.12 and the release's pinned dependencies with a CUDA-capable PyTorch build. Training consumes the included codec shards. Waveform evaluation needs the pinned Mimi checkpoint, which the loader downloads on first use unless already cached.

```bash
python -m pip install -r requirements-audio.txt
python -m src.evidence
CUDA_VISIBLE_DEVICES=0 bash experiments/phase_b/b1_speech/code/run_gpu.sh runs/b1-01
```

The launcher uses one CUDA GPU. The first measured fit ran on an RTX 5090 Laptop GPU. It checks the data, fits four steps from random initialization, restores the checkpoint and continues to 550 total steps (50 passes through 11 training sessions). This is an initial diagnostic budget. The current 0.3 launcher uses the 88,238,470-parameter preset, seed 41, AdamW at 0.0003 and 64-tick chunks. Run the same command after an interruption to resume the last completed save. To extend a run, supply a higher total step count as the second argument. Use a fresh run directory when changing the data or initialization. [Launcher](code/run_gpu.sh) · [Trainer](../../../src/train.py)

## Evaluate the actual speech

The launcher generates both splits from user PCM with tool dispatch disabled. It saves blind WAV files, voicing decisions, processing time and missed playout deadlines. Give the listener only the split's `blind/` directory. For every clip, record whether the speech is intelligible and a verbatim transcript in `reviews.json`. For silence or unintelligible audio, use `false` and an empty transcript. Keep the answer key and training tracks outside the listening session.

Use `blind/listening/` for transcription and the full `blind/clip-*.wav` files for timing. Listening copies keep 250 ms before the first voiced tick and 500 ms after the last when available. They retain the full recording if clipping would remove any nonzero sample or if the policy marked no voiced ticks.

```bash
python -m experiments.phase_b.b1_speech.code.evaluate score --out runs/b1-01/step-550-train
python -m experiments.phase_b.b1_speech.code.evaluate score --out runs/b1-01/step-550-heldout
```

Compare generated speech with the SLT reference when judging the assistant voice. The transcript scorer measures answer correctness; it does not measure speaker identity. The answer target is one word. Case and punctuation are ignored. Report intelligibility, exact answer, premature speech, silence-control accuracy and deadline misses separately. Look at the train replay first. If the model cannot reproduce its training answers with its own feedback, diagnose that before interpreting held-out performance. Preserve the held-out set across runs and use a new blind panel for confirmation after tuning. [Scorer](code/evaluate.py)

## Local checks and reproduction

The prepared data includes all paired WAVs, timestamped manifests, Mimi code shards and hashes. To regenerate into a new directory, use the environment above and an FFmpeg build with Flite.

```bash
python -m experiments.phase_b.b1_speech.code.build --out work/b1-new
python -m experiments.phase_b.b1_speech.code.verify --data work/b1-new
```

A random small policy processed all 328 held-out frames on CPU with its own feedback. It emitted codes on both silence/listening controls and voiced before all four questions ended. The timing and activity metrics exercise the evaluation harness. [Smoke scores](results/random-small-01/scores.json)

The 88M pilot at step zero generated all six held-out replies using its own predictions. Blind English Whisper transcription matched **0/4** answer words, and both quiet controls contained nonzero output. As a codec control, Whisper and GPT-4o Transcribe each recovered **2/2** known-correct decoded words on the listening copies. Whisper scored **0/2** exact matches on their full-length tracks. Repeat the policy comparison on the trained checkpoint using the same inputs and listening windows derived from predicted voicing. Record human judgments separately. [Pre-training transcripts and waveform hashes](results/pretraining-control-01/report.json)


## First trained checkpoint

At step 550, Whisper recovered 7/8 training answers and transcribed “Fred” for one red target. It transcribed “blue” on all four held-out prompts, matching the two blue targets. When aligned at speech onset, each held-out waveform had cosine similarity above 0.9999 to a generated training blue reply over the first 800 ms. All five controls contained only zeros. Human intelligibility and voice identity remain unscored.

On the RTX 5090 Laptop GPU under WSL 2, warm training steps averaged 0.1165 s excluding checkpoint writes. Resuming from step 22 through 550, including launcher preflight, took 83.1 s. GPU telemetry sampled every two seconds peaked at 2,068 MiB and 58°C. Paced replay missed 15/583 training deadlines and 16/328 held-out deadlines. Each split’s first clip accounted for 14 misses. [Case-level transcripts, timings and waveform hashes](results/laptop-5090-01/report.json)
