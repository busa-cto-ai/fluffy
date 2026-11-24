# B1 matched phrasing experiment

Can the owned policy learn a spoken color across changes to the preceding statement and intervening pause? All runs use the 88M pilot on the laptop. The output vocabulary is red and blue in the English Flite SLT voice.

## Design fixed before scoring

- Compare seed 41 at initialization, the original 550-step fit, and a fresh 550-step fit with the same optimizer, learning rate and chunk size. The new fit adds 32 sessions to the original 11. The 32 additions cross four statements, two training voices, both colors and two pauses (3 or 9 ticks after the longer statement in each color pair). The comparison matches optimizer updates. The number of repetitions per recording changes.
- Freeze two fresh statement forms, “The color I say is …” and “I want … today.” Use familiar follow-up questions, both pauses, familiar voice kal and held-out input voice awb. Neither statement enters either fit. Each of eight pairs tests both answers. The question audio and its onset match within each pair. One added form uses the original “I pick …” wording. All additional training recordings were checked for waveform-hash overlap against the admitted evaluation sets before fitting.
- Score identical reserved PCM across all three checkpoints. Local Whisper small.en transcribes the free-running assistant audio. Count a pair only when both exact words are correct. Report the two voices separately and compare with decoded reference waveforms. Check for premature speech and replay both original held-out quiet controls. For this small diagnostic, a clean pass requires all eight pairs, no early speech and both controls quiet. A single synthetic speaker per condition limits the inference about speaker transfer.

## Results

| Checkpoint | Exact words | Pairs, familiar kal | Pairs, held-out awb | Early speech |
| --- | ---: | ---: | ---: | ---: |
| Step zero | 0/16 | 0/4 | 0/4 | 16/16 |
| Original 11 sessions, step 550 | 7/16 | 1/4 | 0/4 | 0/16 |
| Expanded 43 sessions, step 550 | 7/16 | 0/4 | 0/4 | 0/16 |

The expanded fit said “blue” on 15 reserved recordings and stayed silent on one. Local Whisper recognized the intended color in all 16 user inputs. The waveform comparison agreed with Whisper on all 16 generated answers, and both separate quiet controls contained only zero PCM samples. A score of 7/16 words masks the failure to change answers within a pair. [Initial](initial.json) · [Original](original.json) · [Expanded](expanded.json) · [Checkpoint, training and controls](fit.json)

On the 32 **added training recordings**, the same checkpoint produced 31 blue replies and one red. It scored 17/32 words and 1/16 pairs. This puts a failure inside the training set itself. A single 550-step run also gives each of the 43 sessions fewer repetitions than the original 11-session fit. To diagnose it, take a failed training pair and compare the model’s predictions under reference assistant history and its own generated history. Check the prepared user codes against streaming re-encoding first. Inspect the first tick and codebook where the two reference answers diverge. [Training replays](training.json)

## Reproduction

From the repository root, use the pinned B1 environment and cached Mimi, BERT and local Whisper weights. Generate the additional training audio, encode it on CPU as in the original fit, then combine the approved shards and train.

```bash
ex=experiments/phase_b/b1_speech
py=experiments.phase_b.b1_speech.code
python -m "$py.phrasing_fit" train --out work/b1-phrasing/clean-train
python -m src.prepare work/b1-phrasing/clean-train/manifest.jsonl --device cpu --out work/b1-phrasing/clean-codec
python -m src.shards --index "$ex/data/paired-v1/train/codec" work/b1-phrasing/clean-codec --out work/b1-phrasing/combined
python -m src.train --data work/b1-phrasing/combined --device cuda --steps 550 --save-every 110 --out runs/b1-phrasing-01/fit
python -m "$py.crossed_panel" render --panel reserved-phrasing --checkpoint runs/b1-phrasing-01/fit/last.pt --out runs/b1-phrasing-01/expanded
python -m "$py.score_crossed" --crossed runs/b1-phrasing-01/expanded --whisper work/whisper-small.en --out runs/b1-phrasing-01/expanded/score.json
```

The reserved WAVs ship with their manifest. Regenerate them with `python -m experiments.phase_b.b1_speech.code.phrasing_fit reserved --out work/b1-phrasing/reserved`. Admission pins the exact recordings, target voice, split and training codec payloads. [Review manifest](../../../../../datasets/review/b1-phrasing.jsonl) · [Reserved prompts](../../data/reserved-phrasing/manifest.jsonl)
