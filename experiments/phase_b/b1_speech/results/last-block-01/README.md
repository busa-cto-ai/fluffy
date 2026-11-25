# B1 last temporal block adaptation

## Fixed comparison

Start from the ordinary first-codebook checkpoint. Update only the twelfth temporal Transformer block. Use the same 43 admitted English sessions as its parent. Each answer minibatch crosses red and blue with kal and rms for one phrasing and pause, plus one rotating quiet control. Shuffle the ten minibatches per pass with seed 41 and train for 12 passes (120 updates). Use FP32 AdamW, learning rate 0.00002, weight decay 0.01 and gradient norm cap 1. Use the final checkpoint.

For each answer, average the voice/silence loss across ticks and the teacher-forced eight-codebook loss across voiced tokens. Add a first-codebook cross-entropy term at voice onset. Average these session losses with the quiet control's voice loss. Assistant targets use the single SLT voice. The depth projection, codec heads, voice gate and all other policy parameters stay frozen.

Reserve two previously unused statements, “I settled on …” and “For this round my choice is …”, before training. Cross both colors with the two pauses and the familiar kal or held-out awb voice. Evaluate the baseline and adapted checkpoint on identical user WAVs with autonomous voice timing and generated assistant feedback. The primary transfer measure is both exact spoken answers in each held-out-voice pair. Report the familiar voice, premature speech, and two held-out quiet controls separately. A clean pass requires all eight fresh pairs, no early speech and both controls silent.

## Results

| Checkpoint | Training pairs | Fresh kal pairs | Fresh awb pairs | Exact fresh words |
| --- | ---: | ---: | ---: | ---: |
| Ordinary head baseline | 10/16 | 0/4 | 0/4 | 8/16 |
| Last block adapted | 12/16 | 1/4 | 0/4 | 9/16 |

The gain came from one blue answer to “For this round my choice is blue” in the kal voice at the shorter pause. Every other fresh transcript stayed the same. On awb, each checkpoint gave six red replies and two silent replies. Whisper recovered the intended color in all 16 user recordings. Both checkpoints waited through all fresh questions and produced zero PCM on both quiet controls. The waveform-template scorer agreed with the exact-word pair scores.

The 120 updates changed 6,298,368 parameters in ten tensors, all in block 12. With the reference assistant history, onset code accuracy moved from 33/40 to 34/40. The primary held-out-voice measure stayed at 0/4. Keep the ordinary checkpoint as the baseline. The next diagnostic tests immediate color repetition and then inserts a delay and a follow-up question while preserving the input word recording. [Fit settings, group membership, transcripts and hashes](report.json)

## Reproduction

Use the B1 environment and local checkpoint from the ordinary head-only fit. Run from the repository root with the cached Mimi and Whisper weights.

```bash
run=runs/b1-last-block-reproduction
ex=experiments/phase_b/b1_speech
modules=experiments.phase_b.b1_speech.code
parent=runs/b1-onset-01/fit/ordinary.pt
python -m "$modules.last_block_fit" --checkpoint "$parent" --out "$run/fit"
for arm in baseline adapted; do
    checkpoint="$parent"
    if [[ "$arm" == adapted ]]; then checkpoint="$run/fit/last.pt"; fi
    dest="$run/$arm"
    python -m "$modules.crossed_panel" render --panel block-confirmation --checkpoint "$checkpoint" --out "$dest/fresh"
    python -m "$modules.score_crossed" --crossed "$dest/fresh" --whisper work/whisper-small.en --out "$dest/fresh/score.json"
    python -m "$modules.evaluate" render --data "$ex/data/paired-v1" --split heldout --device cuda --checkpoint "$checkpoint" --out "$dest/controls"
done
manifest=work/b1-phrasing/clean-train/manifest.jsonl
dest="$run/adapted/training"
python -m "$modules.crossed_panel" render --training-manifest "$manifest" --checkpoint "$run/fit/last.pt" --out "$dest"
python -m "$modules.score_crossed" --manifest "$manifest" --crossed "$dest" --whisper work/whisper-small.en --out "$dest/score.json"
python -m "$modules.report_last_block" --run "$run" --out "$run/report.json"
```

The report reuses the ordinary checkpoint's archived training scores. Both arms generated new confirmation and quiet-control audio. The scorer checks listening WAV hashes and reads the quiet-control PCM. [Fresh prompts](../../data/block-confirmation/manifest.jsonl) · [Baseline checkpoint and training scores](../onset-head-01/README.md)
