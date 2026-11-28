# Does Fluffy hear “opening” or “closing”?

Eight earlier requests for clinic opening times elicited closing times after the correct handbook had been opened. The prior panel paired each service with only one field. This study asks for both times at the same service, on the same weekday, from the same handbook. The audio is the only input that identifies the requested field. [Earlier result](weekday-position.md) · [Protocol](data/field-pairs.json)

## Caller and handbook controls

The clinic panel has 30 pairs across five weekdays, three word orders and two synthetic American-English callers. Its opening questions are the original 30 WAVs, verified byte for byte. Each paired script substitutes “closing” for “opening”. Each utterance is synthesized separately, so the acoustic differences can extend beyond that word. The office and library contribute 20 further pairs in a different sentence form and two other voices. Whisper independently recognized the intended field word on all 100 incoming recordings. It receives no handbook and supplies no inputs to Fluffy. [Caller inventory](../../../datasets/receptionist-v1/development-field-paired.jsonl) · [Panel generator](code/field_pairs.py)

Each pair has two populated handbook editions and an empty control. The opening and closing values in the two editions are four distinct times. We record Fluffy’s chosen service, weekday, field, source and passage span, then independently transcribe its generated waveform. A four-time pass requires hearing both requested times, including a.m. or p.m., under both editions. All arms use candidate 05’s single output voice and the same 480 ms endpoint to reduce premature turn endings. The endpoint is a study control. [Spoken evaluation](code/field_review.py)

## Matched acoustic training

We compare the released listener with two adaptations initialized from its field attention vector and its three-way field classifier. Each fit receives a matched set of English questions without schedule values. The two-clause scripts change both wording and duration. Each batch also includes the same draws from earlier first- and second-turn training recordings. We freeze the speech encoder, service and weekday readouts, retriever, reader and renderer. Training writes optimizer checkpoints every 500 steps. The fixed 6,000-step endpoints are evaluated without selecting a checkpoint on the new development questions. [Trainer](code/field_fit.py) · [Short scripts](../../../datasets/receptionist-v1/train-field-short.jsonl) · [Two-clause scripts](../../../datasets/receptionist-v1/train-field-long.jsonl)

All 180 short questions and 153/180 two-clause questions produced a single turn at 480 ms. Both fits used the same 153 intact script pairs, alongside 4,325 rehearsal tracks. Median recording lengths including silence were 3.25 and 5.02 seconds across the full inventories. Both readouts learned all 153 fitting labels. On the earlier controls all three listeners scored 120/120 for opening. For closing, candidate 05 scored 118/120, the short fit 116/120 and the two-clause fit 114/120. Their room scores were 118, 120 and 119 of 120, respectively. [Training endpoints and control scores](results/field-pairs-training.json)

## What changed in the spoken answer?

| Listener | Clinic opening recognized, of 30 | Clinic closing recognized, of 30 | All four clinic times, of 30 pairs | All four office/library times, of 20 pairs | Audible abstentions, of 100 empty catalogues |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate 05 | 22 | 30 | 22 | 19 | 100 |
| Trained on short questions | 29 | 30 | 29 | 18 | 100 |
| Trained on two-clause questions | 30 | 30 | 30 | 18 | 100 |

Every listener issued one lookup per request and opened the correct source under both populated editions on all 100 recordings. Each selected the correct time span whenever it correctly interpreted the full request. Every correct response plan yielded an exact normalized Whisper transcript. All eight original clinic errors occurred in the acoustic field decision, six from one caller and two from the other. Adjusting 771 existing parameters corrected seven with the short questions and all eight with the two-clause questions. Across both services in the transfer panel, both fits newly heard the Thursday office closing request as opening. The other two missed recording pairs both involved the same caller asking about the library on Thursday. One requested field and one weekday were misheard. The weekday error changed the audible time in just one edition. [Matched outcomes and first errors](results/field-pairs-spoken.json)

For the Monday clinic question with the weekday last, candidate 05 said “We close at 4:30 p.m.” Both adapted listeners answered “We open at 7:40 a.m.” Replacing the handbook then changed their answer to 10 a.m. Removing it elicited “I don’t know.” The same recording, source identity and output voice were used throughout. [Caller](../../../work/receptionist/callers/development-field-paired/field-paired-1-0-2-af_sarah-0.wav) · [Candidate 05](../../../runs/receptionist-field-pairs-01/parent/field-pairs/field-paired-1-0-2-af_sarah-0-original.wav) · [Two-clause listener](../../../runs/receptionist-field-pairs-01/long/field-pairs/field-paired-1-0-2-af_sarah-0-original.wav) · [Revised edition](../../../runs/receptionist-field-pairs-01/long/field-pairs/field-paired-1-0-2-af_sarah-0-revised.wav)

## Changing the field during playback

In Chromium, two prerecorded callers asked for Monday’s office opening time, then asked for the closing time while Fluffy’s answer was audible. Each listener opened the correct edition, planned 3:10 p.m. first and produced “We close at 5:50 p.m.” on both interruptions, as independently transcribed from browser playout. Across the first six calls, the previous answer stopped 33–109 ms after correction onset. Capture lost zero microphone samples. There were two missed playout slots on one two-clause listener call, at ticks 81–82 between publication of the first answer and the caller’s interruption. The parent, short and two-clause runs recorded 0, 5 and 12 compute ticks above 80 ms across 429 frames per listener. [Candidate 05](results/field-pairs-browser-parent-grace2.json) · [Short fit](results/field-pairs-browser-short-grace2.json) · [Two-clause fit](results/field-pairs-browser-long-grace2.json)

We repeated the two-clause fit and candidate 05 in reverse order on byte-identical caller inputs. Both again spoke the correct replacement on both calls. The two-clause fit missed three playout slots on the same caller and zero on the other. Candidate 05 missed zero on both, although ten compute ticks exceeded 80 ms. Across all ten calls the recorded replacements were exact, with five missed playout slots over 2,145 frames. These replays support the field correction on the tested wording. They leave the cause of the repeated deadline misses open. [Two-clause repeat](results/field-pairs-repeat-browser-long-grace2.json) · [Candidate 05 repeat](results/field-pairs-repeat-browser-parent-grace2.json)

Candidate 05 remains the live baseline. The two-clause fit is the strongest clinic listener in this comparison. Promotion needs evidence that it retains closing-time recognition across different caller voices and wordings. The repeated playout misses also warrant a timing check on the intended serving hardware.

## Reproduction

From the repository root, generate caller audio in the local Kokoro environment. Use the local Mimi/PyTorch environment, candidate 05 weights, prior weekday training feature banks and the local English Whisper checkpoint for the remaining commands.

```bash
pkg=experiments.scaling.receptionist.code
run=runs/receptionist-field-pairs-01
python -m "$pkg.field_pairs" paired short long
for task in short long fit; do
  python -m "$pkg.field_fit" "$run" "$task"
done
for task in inputs parent short long summary; do
  python -m "$pkg.field_review" "$run" "$task"
done
# Make Playwright resolvable by Node for the paced browser runs.
for arm in parent short long; do
  python -m "$pkg.field_review" "$run" browser --arm "$arm"
done
for arm in long parent; do
  python -m "$pkg.field_review" "$run" browser --arm "$arm" --repeat
done
```
