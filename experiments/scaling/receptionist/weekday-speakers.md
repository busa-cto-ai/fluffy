# Recognizing the weekday across caller voices

Two held-out voices previously asked the same 24 receptionist questions. Candidate 05 recognized every weekday from one and 13/24 from the other. All 11 errors selected Thursday. Local Whisper small.en transcribed all 48 questions correctly. We tested whether the existing causal speech states contain enough information for a better weekday decision. [Earlier listener diagnosis](results/proposal-verification-callers.json)

## What changed

Both training arms start from the same listener. Each fits 1,157 parameters, comprising the weekday attention pooling vector and the five-way weekday classifier. At inference the updated weights occupy the existing tensors. The service and field readouts, temporal Transformer, frozen Mimi and output voice use their original parameters. No caller question supplies a handbook answer. [Training protocol](data/weekday-speakers.json) · [Readout implementation](code/weekday_fit.py)

The fitting corpus crosses three English question forms, three services, five weekdays and three requested fields. The familiar-voice arm hears all 135 scripts in two previously used voices. The varied-voice arm hears the same scripts twice with six voices rotated across five-day groups. The two arms see matching questions and the same original first-turn and second-turn rehearsal examples on each update. Each runs 6,000 updates and saves a resumable checkpoint every 500. [Dataset and manifests](../../../datasets/receptionist-v1/README.md) · [Streaming feature extraction](code/weekday_states.py)

Two separate calibration voices determine the checkpoint. A further two voices speak a new question pattern in the development panel. On this panel each group of five weekdays shares its handbook, producing three distinct exceptions and one common default. Replacing the handbook changes the target for every weekday. We run the entire question through listening, SEARCH, READ and speech production with the original, revised and empty catalogues. Whisper small.en transcribes the resulting waveform. [Handbooks and caller scripts](code/weekday_speakers.py) · [Spoken scoring](code/weekday_replay.py)

## Calibration and training endpoints

The parent recognized all 90 calibration weekdays, and the registered selection rule retained step zero in both arms. Both selected state dictionaries were tensor-identical to candidate 05. To inspect learning we exported the completed step-6,000 endpoints and assessed them separately. Neither training endpoint qualified through the original selector. [Selected models](results/weekday-speakers-listener.json) · [Fixed endpoints](results/weekday-speakers-endpoints.json)

With the two familiar training voices, the trained readout moved the earlier diagnostic from 37/48 to 43/48 and the original first- and second-turn controls from 358/360 to 345/360. Six training voices produced 35/48 and 360/360, respectively. Both endpoints and their parent scored 90/90 on the fresh weekday-final wording. Swapping just the familiar arm's pooling weights recovered four diagnostic weekdays and retained the original aggregate control score. Swapping only its classifier recovered eight and lost 16 on the controls. These substitutions test where the training changed the listener's decision. [Independent pooling and classifier substitutions](results/weekday-speakers-readout.json)

We added a matched second wording on the two fresh voices. “What time does the office open for visitors on Monday?” becomes “On Monday what time does the office open for visitors?” Both versions use the same words, site, field, handbooks and target values. The entire sentence is resynthesized, so timing and prosody can also change. This is an additional development comparison. [Additional caller manifest](../../../datasets/receptionist-v1/development-weekday-fronted.jsonl)

## Word timing as acoustic supervision

The next fit uses the same 270 six-voice training examples. Kokoro supplies the start and end of the weekday in its phoneme clock. We compare the recreated speech envelope with the admitted waveform, map the word to 80 ms codec frames, and allow two following frames for causal processing. The added loss rewards attention probability inside this interval. We supervised the timing only when the whole teacher interval fell within the final detected turn. This admitted 191/270 recordings. In 66 others the interval extended past the endpoint, and in 13 a pause split the question. Those 79 examples retained their classification loss. The alignment check found zero lag at 5 ms resolution on all 270 recreated envelopes. The zero-weight control must reproduce the previous six-voice endpoint tensor for tensor. Inference uses the original listener API. [Training protocol](data/weekday-localization.json) · [Waveform alignment](code/weekday_alignment.py) · [Training objective](code/weekday_localization_fit.py)

The zero-weight control reproduced every parameter of the earlier six-voice endpoint. On the 191 fully visible training words, the mean attention inside the reference window went from 82.1% before fitting to 89.4% with classification alone and 99.8% with word timing. Both trained heads recognized 35/48 weekdays on the earlier two-voice diagnostic and 90/90 on the fresh weekday-final wording. The word-timed head retained 359/360 earlier first- and second-turn weekdays, compared with 360/360 for its matched control. The training attention measurement establishes that the added loss changed the head. Whether it reads the intended word on new speech requires a held-out window check. [Matched fits and acoustic outcomes](results/weekday-localization.json)

## Can the frozen speech states identify the difficult weekday?

Local Whisper supplied an approximate word interval on each of the original 48 development recordings. We pooled the same causal listener states inside that interval and two following frames, using each listener's own weights. Only the scorer used the weekday label. Candidate 05 went from 37/48 to 48/48, recovering all 11 errors. The timing-supervised endpoint went from 35/48 to 48/48. Both retained 24/24 on the difficult voice when the window was shifted one codec frame in either direction. [Word-level interventions](results/weekday-word-probe.json)

A position control limits the conclusion. A single fixed window per speaker, derived from the other 23 recordings without weekday labels, also achieved 48/48 with both listeners. Every question used the same carrier sentence. A same-length window *following* the word scored 19/48 for candidate 05 and 6/48 for the timing-supervised listener. These results establish that the existing hidden states carry usable weekday information and that pooling location can determine the answer on this wording. They leave open how to locate an arbitrarily placed weekday without timing information at inference. [Window controls and eligible counts](results/weekday-window-controls.json)

## Do microphone decisions change the spoken answer?

On the 48 earlier diagnostic recordings, the familiar-voice endpoint increased correct spoken replies from 53/144 to 60/144 across the three supported handbook conditions. Eleven replies improved and four previously correct replies were lost. It also recognized 258/270 earlier second-turn weekdays against the parent's 268/270. The six-voice and timing-supervised endpoints each produced 52/144 correct supported replies. All four listeners spoke an abstention on 48/48 empty catalogues. The difficult panel uses the earlier diagnostic reader in every arm; the new nine-handbook panel uses candidate 05's reader throughout. [Spoken diagnostic and controls](results/weekday-speakers-diagnostic.json)

On the two new voices, all four listeners recognized the weekday in every recorded question, whether it came first or last. The same nine handbooks served both word orders. A paired success below requires the original and revised handbooks to produce their respective correct answers for one recording.

| Fresh question order | Correct weekday | Correct source under both editions | Correct spoken value under both | Exact spoken sentence under both | Empty-catalogue spoken abstention |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weekday last | 90/90 | 90/90 | 88/90 | 80/90 | 90/90 |
| Weekday first | 90/90 | 88/90 | 86/90 | 79/90 | 90/90 |

These values held for the parent and all three fitted endpoints. Putting the weekday first caused two site errors. Across 360 populated calls per listener, all three endpoints produced exactly the parent's speech plan and identical scored PCM. Independent Whisper transcription recovered the weekday on all 180 incoming recordings. These two held-out voices and question patterns reached a recognition ceiling. [Weekday-last replays](results/weekday-speakers-spoken.json) · [Weekday-first replays](results/weekday-fronted-spoken.json) · [Weekday-last input audit](results/weekday-speakers-input.json) · [Weekday-first input audit](results/weekday-fronted-input.json)

On the weekday-last panel, 12 of 178 correctly planned replies missed exact waveform transcription. All twelve gave the correct digits and rendered “room” as “ROM” or “RIM” in Whisper. The original teacher and its frozen Mimi reconstruction transcribed correctly on all three distinct affected lines. The generated voice also missed “room” on two of the three in an earlier isolated rendering. Across 36 distinct correctly planned replies, the median rendered-to-reference duration ratio was 1.17 and the median pitch-contour correlation was 0.40. These measures use candidate 05's existing voice. The listener's earlier blind texture preference remains the human listening result. [Acoustic measurements, controls and error counts](results/weekday-speakers-outcomes.json) · [Blind listening](results/voice-review-05.json)

## Interruption during browser playback

Two held-out synthetic callers asked for Monday's room and interrupted the playing reply to ask for Friday's. We injected each recording at microphone pace in Chromium and measured when the old answer stopped in captured playout. All six runs retrieved the correct handbook edition, planned room 376 for Monday, and switched to room 293 for Friday. Only “Please use” played before interruption. Whisper transcribed each replacement as “Please use ROM 293.” All six passed the replacement-value check and missed the exact-sentence check.

| Listener | Stop time, Aoede | Stop time, Eric | Compute ticks over 80 ms | Missed playout slots |
| --- | ---: | ---: | ---: | ---: |
| [Candidate 05](results/weekday-speakers-browser-parent.json) | 57.46 ms | 21.08 ms | 1 | 0 |
| [Two-voice endpoint](results/weekday-speakers-browser-familiar-final.json) | 57.46 ms | 31.88 ms | 0 | 0 |
| [Word-timed endpoint](results/weekday-speakers-browser-localization-localized.json) | 57.46 ms | 21.08 ms | 0 | 0 |

Capture was contiguous across all six runs. These timings measure two recorded interruptions replayed through three listeners. Human interruption timing and speaker-to-microphone echo remain separate live checks.

## Reproduction

Run from the repository root with local model weights. Use the Kokoro teacher environment for the caller generation command, then the project speech environment for feature extraction, fitting and replay.

```bash
pkg=experiments.scaling.receptionist.code
run=runs/receptionist-weekday-speakers-01
mkdir -p "$run"
python -m "$pkg.weekday_speakers" fresh calibration fit fronted
# The alignment command also uses the local teacher environment.
python -m "$pkg.weekday_alignment" "$run"
python -m "$pkg.weekday_states" "$run" retention rehearsal diagnostic fresh calibration fit
python -m "$pkg.weekday_fit" "$run"
python -m "$pkg.weekday_endpoints" "$run"
python -m "$pkg.weekday_readout_audit" "$run"
python -m "$pkg.weekday_localization_fit" "$run"
python -m "$pkg.weekday_replay" "$run" inputs
python -m "$pkg.weekday_replay" "$run" inputs --fronted
for arm in parent familiar-final varied-final localization-localized; do
  python -m "$pkg.weekday_replay" "$run" "$arm"
  python -m "$pkg.weekday_replay" "$run" "$arm" --fronted
done
for arm in familiar-final varied-final localization-localized; do
  python -m "$pkg.weekday_replay" "$run" "$arm" --diagnostic
done
python -m "$pkg.weekday_replay" "$run" summary
python -m "$pkg.weekday_replay" "$run" summary --fronted
python -m "$pkg.weekday_replay" "$run" summary --diagnostic
python -m "$pkg.weekday_outcomes" "$run"
python -m "$pkg.weekday_word_probe" "$run"
python -m "$pkg.weekday_readout_audit" "$run" --window-controls
# Chromium uses the project's installed Playwright package.
python -m "$pkg.weekday_duplex" "$run" parent
python -m "$pkg.weekday_duplex" "$run" familiar-final
python -m "$pkg.weekday_duplex" "$run" localization-localized
```
