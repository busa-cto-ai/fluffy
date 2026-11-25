# Does the first codebook projection retain the spoken color?

## Fixed comparison

Use the ordinary head-only checkpoint. Take two measurements from each English recording at the last tick allocated to the statement and again at the scheduled answer onset. Compare the 768-dimensional speech state to the 128-dimensional input of the first codebook head. As a control for how feature scaling affects ridge fitting, also express the retained subspace in orthonormal coordinates using the frozen projection weights. This control uses no labels.

Fit the existing centered ridge classifier separately for each representation and time point, using the 32 admitted training recordings (kal and rms). Keep its regularization rule and decision threshold fixed. At each time point, all readouts use the same audio frames and the same silent assistant history. No assistant reply enters the features. Check that applying the first head to the projected vector reproduces its live logits.

The primary outcome is both words correct on a matched red/blue pair at scheduled answer onset on the onset-confirmation panel. Report the familiar kal and held-out awb voices separately. Use the earlier reserved-phrasing panel to check consistency and leave each training voice out in turn to test speaker transfer on familiar wording. Both reserved panels have been examined in earlier experiments. Treat this as a diagnostic of the saved model. The probes receive known timing and predict a label for a single recording.

## Results

Each cell counts pairs where the classifier identified both colors on separate recordings. The first two rows are the primary comparison at scheduled answer onset.

| Panel and voice | Speech state (768) | First-head input (128) | Orthonormal retained space (128) |
| --- | ---: | ---: | ---: |
| Onset confirmation, kal (familiar) | 2/4 | 3/4 | 3/4 |
| Onset confirmation, awb (held out) | 0/4 | 1/4 | 1/4 |
| Earlier reserved phrasing, kal | 2/4 | 1/4 | 2/4 |
| Earlier reserved phrasing, awb | 1/4 | 1/4 | 2/4 |
| Training voices and forms, fitted and scored on the same recordings | 16/16 | 15/16 | 15/16 |

On the primary panel the projected probe gained two pairs and lost none relative to the upstream probe. On the earlier panel it lost one familiar-voice pair. The ordinary speech model itself spoke both words correctly on 2/8 primary pairs. The 4/8 projected-probe result measures which label a separately fitted classifier can recover with the answer time supplied. [Case predictions for every representation, cutoff and voice](report.json) · [Generated speech comparison](../onset-head-01/README.md)

At statement end the familiar voice showed a clear projection difference: across the two panels the upstream probe passed 6/8 pairs and the projected probe passed 0/8. The held-out voice scored 0/8 with both. The two gap variants share the same input up to statement end, so these repeated prefixes count as one acoustic example per statement and color. The projection feeds the depth decoder; the temporal core retains its own state through the question.

At answer onset, the upstream probe gave blue a higher score than its paired red on **7/8 held-out-voice pairs**, yet only 1/8 pairs put both recordings on the correct sides of the training-fit threshold. The projected probe ordered 5/8 correctly and classified both words on 2/8. This suggests a speaker-dependent shift in the scores alongside some retained color information. A real turn supplies only one recording, so within-pair ordering cannot substitute for a correct answer. In the separate training-only voice holdouts, both representations passed 1/8 kal pairs when fitted on rms, and 4/8 rms pairs when fitted on kal, at onset. The speech-state scores and predictions on the earlier reserved panel reproduced the prior probe within the recorded tolerance of 0.0001.

## Training decision

Keep the ordinary checkpoint as the comparison. Next adapt the **last temporal Transformer block** while freezing the depth projection, first codebook head and remaining weights. Use balanced red/blue examples across the training voices and supervise the correct code at voiced onset. This tests whether the upstream state can put individual recordings on the correct side of the existing head's decision boundary across speakers. Keep awb out of training and evaluate freely generated single-voice speech on fresh matched prompts, with early-speech and quiet controls. The two available panels give mixed projection results at response onset; they justify this small upstream trial but cannot establish which adaptation will work best.

## Reproduction

Use the laptop B1 environment, the local ordinary checkpoint from the head-only comparison, and the admitted training WAVs. The code verifies checkpoint and manifest digests, checks each WAV against its review and rejects repeated input hashes across the three sets. Both measurements use the same Fluffy streaming tick. For the control, projecting the speech vector onto the right singular vectors of the depth projection preserves its row space. Reapplying the singular values, left basis and bias must reconstruct the live 128-dimensional vector within FP32 tolerance.

```bash
python -m experiments.phase_b.b1_speech.code.projection_readout --out runs/b1-projection-readout-01/report.json
```
