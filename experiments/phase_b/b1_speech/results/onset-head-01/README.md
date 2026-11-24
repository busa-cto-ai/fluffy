# First-codebook onset training

Can extra supervision at the first voiced tick make the frozen B1 policy speak the right color on unfamiliar wording?

## Fixed comparison

Start both arms from the same 550-step phrasing checkpoint. Train only the first audio codebook's output weight and bias. Each update uses all voiced frames from the parent's 43 admitted training sessions, with recorded previous assistant frames. The ordinary arm gives each voiced frame weight 1. The weighted arm gives each silence-to-voice transition weight 8 and each remaining voiced frame weight 1. Normalize by total weight in each arm. Use 512 full-batch FP32 AdamW updates, learning rate 0.001 and weight decay 0.01, with a fresh optimizer for each arm. Use the final checkpoint in both cases.

Reserve “My vote is …” and “I went with … this time” before fitting. Cross both with both colors, two pauses (3 and 9 ticks), a familiar input voice (kal) and a held-out input voice (awb). Each pair has identical question audio and timing. The assistant targets use SLT throughout. The primary outcome is both exact spoken colors in a pair, scored by local English Whisper; each replay uses the model's own voice gate, codebooks and feedback. Compare against the unchanged parent. Record words, premature speech, and both original held-out quiet controls. A clean pass requires 8/8 fresh pairs, no early speech and both controls quiet. Separately score the 32 added training recordings to distinguish fit from transfer.

## Results

| Checkpoint | Correct training onset codes | Spoken training pairs | Spoken fresh pairs | Exact fresh words |
| --- | ---: | ---: | ---: | ---: |
| Parent | 20/40 | 1/16 | 0/8 | 8/16 |
| Ordinary | 33/40 | 10/16 | 2/8 | 10/16 |
| Onset weight 8 | 35/40 | 12/16 | 2/8 | 10/16 |

Both fits updated 264,192 parameters. Every other policy tensor was bitwise identical to the parent. With recorded assistant history, both heads also predicted all 220 other voiced first-book codes correctly, up from 217/220. The free-running training replays show that changing this head can change the word actually spoken.

On fresh input, the two fits produced identical Whisper transcripts on every recording. Both passed “My vote is …” in the familiar voice at both pauses. Neither passed a pair in the held-out voice. Whisper recovered the intended color from all 16 user recordings. All three checkpoints spoke early on the same held-out blue request, starting at tick 27 while the question ended at tick 54. Both quiet controls contained only zero PCM samples in every arm. The two new statement forms and two synthetic input voices limit the conclusion about transfer. The eightfold weighting improved training fit and supplied no additional fresh paired success in this run. [Training settings, hashes and case-level transcripts](report.json)

## Reproduction

From the repository root, use the parent B1 Python environment, cached models, and admitted combined codec index. The trainer caches the frozen head inputs from the normal teacher-forced path once. It verifies those activations reproduce the original logits and checks both saved arms against the parent tensor by tensor. Each arm starts with a fresh AdamW optimizer and clips the gradient norm to 1.0.

```bash
run=runs/b1-onset-reproduction
ex=experiments/phase_b/b1_speech
python -m experiments.phase_b.b1_speech.code.onset_fit --out "$run/fit"
for arm in parent ordinary weighted; do
    bash "$ex/code/replay_onset.sh" "$arm" "$run"
done
python -m experiments.phase_b.b1_speech.code.report_onset --run "$run" --out "$run/report.json"
```

The parent training replays and quiet controls come from the matching archived 550-step run. All three checkpoints generate new audio for the confirmation panel. The two adapted checkpoints also regenerate training replies and quiet controls. The training replay covers 32 added prompts. The fitting data contains those 32 prompts plus the original eight answers and three quiet controls. Each checkpoint and listening WAV has a recorded SHA-256. [Fresh inputs](../../data/onset-confirmation/manifest.jsonl) · [Parent fit](../phrasing-fit-01/README.md)
