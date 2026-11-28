# Which fact did the handbook withdraw?

When a time is withdrawn, the next edition can still contain its digits. The receptionist must connect the status to the requested field, then copy the current value or say “I don't know.” The earlier reader often announced the opening time after its withdrawal. This study keeps the acoustic renderer, Mimi, listener, retrieval weights and context sizes fixed within each comparison. [Previous four-turn replay](instruction-scope.md#four-handbook-revisions-during-browser-playback)

## Data and training

We supplemented the 144 earlier training schedules with 384 new ones. Each has four editions. A schedule keeps its values, field order and clause layout across revisions. Each field independently takes a status phrase and a description. The 48 training combinations draw from eight pairs of status expressions and eight ways to describe each field. Sixteen other combinations are reserved. A third panel uses four new status pairs and four new field descriptions. The three development panels share the same 60 schedules and values. The fact vocabulary is disjoint from training. [Phrase inventory](data/field-binding.json) · [Corpus generator](code/field_binding_data.py)

Two 6,000-update runs repeated the previous field-head training procedure with the expanded corpus. One received only passage-admission labels on the new material. The other also received exact value and abstention labels. Both kept the earlier tasks in the training mix. A third run froze the span-trained reader and learned two linear classifiers on the 768-dimensional mean of each sentence's contextual token vectors. One predicts opening, closing or room. The other predicts current notice, withdrawn notice or other text. Both see sentence labels during training. Every run saves the optimizer and weights every 500 updates. [Matched span trainer](code/authority_span_fit.py) · [Sentence training](code/binding_fit.py)

At publication, the extra 4,614 parameters classify each sentence from the complete READ. If all sentences are classified as field notices, each requested field must have exactly one current supporting sentence. Zero or multiple current statements give abstention for that field. The existing pointers select the exact value within the chosen sentence. Other documents use the parent reader. Applying a single ordinary rule to every weekday and abstaining on conflicting current statements are explicit implementation choices. [Inference](code/binding_reader.py)

## Written interventions

A schedule passes only when the requested field is answered correctly across all four editions, including its exact source span when available.

| Reader | Earlier held-out language / 60 | Seen phrase pairs / 60 | Reserved pairings / 60 | New phrases / 60 |
| --- | ---: | ---: | ---: | ---: |
| Previous span-trained reader | 0 | 2 | 2 | 0 |
| Expanded training, admission labels | 0 | 0 | 1 | 0 |
| Expanded training, exact spans | 0 | 4 | 7 | 7 |
| Same expanded reader plus sentence decisions | 20 | 59 | 59 | 16 |

Each row used a fixed step-6,000 endpoint. The final row adds a training stage and sentence labels as well as the new readout. Its advantage over the expanded span reader measures that combination.

On new phrases, supplying the correct sentence status alone raised the final reader from 16 to 44/60. Supplying only the field identity raised it to 21/60. With both supplied it reached 60/60 using its own token pointers. These interventions locate errors in the learned interpretation of the new wording. [Baseline](results/field-binding-written-baseline.json) · [Admission](results/field-binding-written-admission.json) · [Exact spans](results/field-binding-written-copy.json) · [Sentence decisions](results/field-binding-written-factored.json) · [Independent status and field interventions](results/field-binding-oracle.json)

Another 60 schedules per wording panel kept two different values for one field on the page. Switching which statement was current preserved both numbers and their positions. With reserved combinations, the final reader copied both opposite values on 43/60 schedules, versus 7/60 for the expanded span reader. With new phrases those counts were 7/60 and 2/60. Times were sampled independently of opening before closing in this test. On the new wording, the final reader classified 140 of 240 withdrawn statements as current. [Competing values and sentence confusions](results/field-binding-conflicts.json)

## Spoken evidence

Two new American-English synthetic caller voices asked nine question scripts covering three branches and three fields. Each script used one independent handbook and was rendered by both voices. Each recording was replayed against four editions with new wording and an empty corpus. The listener recognized branch and field on all 18 recordings and weekday on 17. All three readers retrieved the intended revision on all 72 nonempty trials and abstained on all 18 empty ones. The previous reader passed all four edits on 0/18 recordings. The expanded span reader and sentence classifier each passed 2/18. Each succeeded on one script in both voices, the clinic opening time for the span reader and the library room number for the sentence classifier. Speech scores require both the recorded source span or null and the correct value or abstention in Whisper's transcription. [Caller manifest](../../../datasets/receptionist-v1/development-field-binding.jsonl) · [Previous reader](results/field-binding-callers-baseline.json) · [Expanded span reader](results/field-binding-callers-copy.json) · [Sentence decisions](results/field-binding-callers-factored.json)

On the previous 30 library recordings with different held-out handbook wording, the sentence classifier passed all four revisions on 11/30, versus 1/30 for the expanded span reader and 0/30 for the earlier baseline. On the older instruction test it retained 11/20 complete pairs of opposite rules. On the earlier human two-edition schedule task it retained 8/36 after clock normalization and 7/36 strictly. [Previous field panel](results/field-authority-spoken-copy.json) · [Expanded span reader](results/field-authority-spoken-binding-copy.json) · [Sentence decisions](results/field-authority-spoken-binding-factored.json) · [Opposing instructions](results/instruction-scope-spoken-binding-factored.json) · [Two-edition human replay](results/inheritance-human-binding-factored.json)

## Human telephone calls

In 36 English HarperValleyBank recordings, one caller per speaker asked for both branch hours. Branch identity was supplied and the existing listener had to recognize the request for both times. Each call received one independent weekday-invariant schedule, using reserved combinations of training phrases. The four editions retained both hours, withdrew only opening, withdrew only closing, or left the directory empty. An incomplete hours request elicits the configured “I don't know.” Scoring the withdrawals requires the exact remaining span as well as a null for the withdrawn field and an audible abstention. This prevents credit for blindly refusing every request. [Telephone panel and inclusion criteria](human-hours.md) · [Edit generation and scoring](code/binding_human.py)

The original reader passed all four editions for 0/36 callers. The new reader passed for 8/36, all eight whose requests the listener recognized as asking for both hours. Both readers abstained on all 36 empty directories. For one caller, both readers initially said “We open at 5:50 p.m. We close at 6:05 p.m.” The original repeated both times after either withdrawal. The new reader correctly withheld the incomplete schedule in both cases. [Original scores](results/field-binding-telephone-baseline.json) · [New scores](results/field-binding-telephone-factored.json) · [Complete schedule audio](../../../runs/receptionist-field-binding-01/telephone-withdrawals/factored/1258ddf80f084499-current.wav) · [Same caller after withdrawing closing](../../../runs/receptionist-field-binding-01/telephone-withdrawals/factored/1258ddf80f084499-closing-withdrawn.wav)

## Timed handbook replacement

The Wednesday trial reused the exact caller audio, directory, source and numbers from the earlier failure. Each caller asked four times, once per edition. The expected answer was ten a.m., abstain, ten a.m., abstain. The final edition withdrew only opening. The previous reader spoke ten on every turn. With the sentence decisions, both callers received the entire correct sequence using the original wording. [Previous reader](results/field-authority-browser-copy.json) · [Sentence reader](results/field-binding-browser-factored.json) · [Listen to all four answers](../../../runs/receptionist-field-binding-01/browser/factored/parent-grace2/duplex/traces/57757d717fe84e9eb44327105c6082fb/playout.wav)

The expanded span reader alone reached 6/8 turns on the original wording. It withheld the retired time but also withheld the valid time when only opening was current. Under reserved phrase combinations with identical facts, field order and capture, it scored 4/8. Adding sentence decisions scored 8/8 on each wording and passed all four sessions. The eight newly recorded sessions covered 4,340 frames with continuous capture, zero missed playout slots and zero compute steps over 80 ms. The archived baseline adds two comparison sessions. [Expanded reader on original wording](results/field-binding-browser-copy.json) · [Expanded reader on reserved pairings](results/field-binding-crossed-browser-copy.json) · [Sentence reader on reserved pairings](results/field-binding-crossed-browser-factored.json) · [Matched clocks and source revisions](results/field-binding-audit.json)

## Voice and prosody

Across the new synthetic caller panel and the human withdrawal panel, the sentence reader and the previous reader planned the same words on 158 paired editions. All 158 waveforms were identical after trimming digital silence. Six distinct correctly grounded lines from the new caller panel had matching recordings in the single American-English reference voice. Whisper transcribed five whole sentences exactly after clock normalization and recovered the number in the sixth as “Please use ROM 293.” Median speech duration was 1.18 times the reference and median pitch-contour correlation was 0.30. These six lines provide a pronunciation and prosody check. The previous blind comparison still determines the choice of candidate 05 as the active voice. [Audio hashes, reference comparisons and checkpoint audit](results/field-binding-audit.json) · [Listening verdict](results/voice-review-05.json)

## Reproduction

Use the repository's local PyTorch/audio environment. Caller rendering additionally requires the local Kokoro teacher dependencies. Browser trials require Chromium and Playwright. Run each block from the repository root. Saved readers, training checkpoints, per-call traces and 24 kHz audio are under the run directory.

```bash
pkg=experiments.scaling.receptionist.code
run=runs/receptionist-field-binding-01
python -m "$pkg.binding_callers"
python -m "$pkg.field_binding_data" "$run"
python -m "$pkg.authority_span_fit" "$run"
python -m "$pkg.binding_fit" "$run"
for arm in baseline admission copy factored; do python -m "$pkg.binding_review" "$run" "$arm" written; done
for arm in baseline copy factored; do python -m "$pkg.binding_review" "$run" "$arm" new-callers; done
for arm in copy factored; do python -m "$pkg.binding_review" "$run" "$arm" earlier; done
python -m "$pkg.binding_review" "$run" copy browser
for panel in opposing human browser; do python -m "$pkg.binding_review" "$run" factored "$panel"; done
for arm in baseline factored; do python -m "$pkg.binding_human" "$run" "$arm"; done
for arm in copy factored; do python -m "$pkg.binding_browser" "$run" "$arm"; done
python -m "$pkg.binding_conflicts" "$run"
python -m "$pkg.binding_oracle" "$run"
python -m "$pkg.binding_audit" "$run"
python -m unittest "$pkg.test_field_binding"
```
