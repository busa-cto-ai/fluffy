# Saying times and room numbers in longer sentences

Half of the new utterances end with the factual value. In the other half the voice continues, as in “Room one eight five is down the hall.” Train and development have separate sentence forms and whole-value inventories. The renderer receives English words in one American voice. No service, weekday, source, or schedule accompanies a training target. All 672 WAVs match their indexed hashes and aligned phone durations, then end with 500 ms of silence. [Training and development inventories](../../../datasets/receptionist-v1/README.md) · [Wording and sampling](data/voice-phrase-coverage.json)

## Matched acoustic training

The comparison uses the existing paired-carrier renderer and its 12,000-update training schedule. Each minibatch retains its question/statement pair, canonical time and room lines, longer rehearsal example and abstention sampling. One of two sampled carrier lines is eligible for replacement. When the new corpus offers the **same field and literal value**, the fit receives that value in a new utterance. Extra acoustic loss covers the value's aligned phones. A separate random draw chooses among matching new sentences after the ordinary minibatch is drawn. The control is the existing 12,000-step checkpoint. Mimi, speech and text context budgets, retrieval, and the single reference voice are fixed. [Comparison and criteria for blind listening](data/voice-phrase-fit.json)

The free-running comparison uses each renderer's predicted durations. A second render supplies the teacher's phone durations to isolate the effect of timing. The final-value and continued-speech groups have different wording, so a difference between those groups can also reflect which words they contain. Whisper scores the decoded audio for the whole sentence and the factual sequence, including a.m. or p.m. The codec reconstruction serves as a control for transcription errors.

## Reference and control behavior

Whisper recovered **86/96** complete sentences and **95/96** factual values from the reference voice after reconstruction by frozen Mimi. The active candidate 05 produced 18 complete sentences and 67 correct values. The earlier calibration-selected 9,000-update paired voice produced 58 and 88. The matched 12,000-update control produced 62 and 91. Supplying the control with the teacher's phone durations raised complete sentences to 69/96 and left correct values at 91/96. [Free and reference-timed controls](results/voice-phrase-coverage-baseline.json)

With the existing retrieval and reader, the matched 12,000-update control gave the correct value under both handbook revisions on 84/90 questions. It spoke both complete replies correctly on 73/90 and abstained on 90/90 empty-handbook calls. Its familiar-sentence and pitch scores were 48/51 and 7/12. [Control replay](results/voice-phrase-control-replay.json)

## What improved at the matched endpoint?

Across 12,000 updates, 9,541 substitutions used all 499 new lines for which the original corpus had a matching field and value. The other 77 prepared training lines had no matching donor. Restoring the final optimizer checkpoint preserved the update count and exposure history.

| Development measure | Original 12,000-step control | Expanded 12,000-step fit |
| --- | ---: | ---: |
| Exact sentences on new forms /96 | 62 | 73 |
| Exact factual values on new forms /96 | 91 | 95 |
| Exact sentence when other words follow the value /48 | 26 | 36 |
| Median aligned log-mel error on new forms | 4.22 dB | 3.79 dB |
| Exact familiar sentences /51 | 48 | 50 |
| Reference pitch direction on question/statement pairs /12 | 7 | 5 |
| Exact full reply under both handbook revisions /90 | 73 | 83 |
| Exact value under both revisions /90 | 84 | 84 |
| Spoken abstention on empty handbooks /90 | 90 | 90 |

The active candidate 05 scored 78/90 on paired full replies. All three voices received the same retrieval results and speech plans on all 630 calls. On the familiar panel the expanded voice's only transcript discrepancy was “ROM 386” for “room 386.” On the new panel the codec control and expanded voice each missed one numeric sequence under the registered scoring rule, on different recordings. The codec transcript “740 a.m.” lost credit for “seven forty a.m.” The expanded voice's transcript for “six oh five p.m.” was “6 or 5 p.m.” [Endpoint, calibration curves and call traces](results/voice-phrase-fit-development.json)

## What still limits prosody?

The earlier rough-sounding room-number sentence measured 3.16 dB aligned spectral error with the expanded voice and 4.28 dB with candidate 05. This records waveform similarity. Human texture preference for this endpoint remains unmeasured. The expanded voice met six of the seven criteria for blind listening. It missed the required six pitch directions, matching two of seven rising contrasts and three of five falling ones.

Supplying exact reference phone durations still gave 5/12 pitch directions. Replacing the first codec stream as well gave 5/12. Keeping the expanded voice's first stream and supplying the seven reference acoustic streams at reference durations gave 12/12. Substituting either books 1–2 alone or 3–7 alone gave 7/12. These are interventions on previously reviewed sentence pairs. The next prosody fit can take the expanded checkpoint as its starting voice, target rising and falling contrasts on new word-matched pairs, and check whether it retains the gains on factual phrases. Candidate 05 remains the active release. [Paired code substitutions for both endpoints](results/voice-phrase-pitch-interventions.json)

## Reproduction

Create the reference audio in the local Kokoro environment. Run the other commands in the PyTorch speech environment on the laptop GPU.

```bash
python -m experiments.scaling.receptionist.code.voice_phrase_coverage
run=runs/receptionist-phrase-coverage-01
python -m experiments.scaling.receptionist.code.voice encode --encode-split train-phrase-coverage --speech-folder speech-meridiem-v2
python -m experiments.scaling.receptionist.code.voice_phrase_review "$run"
python -m experiments.scaling.receptionist.code.voice_phrase_control "$run"
python -m experiments.scaling.receptionist.code.paired_voice "$run" --phrase-coverage
python -m experiments.scaling.receptionist.code.voice_phrase_endpoint "$run"
```

For the post-training pitch comparison, use the PyTorch environment with the local Kokoro teacher dependencies available.

```bash
python -m experiments.scaling.receptionist.code.paired_pitch_probe "$run/control-endpoint" --endpoint 12000
python -m experiments.scaling.receptionist.code.paired_pitch_probe "$run" --endpoint 12000
python -m experiments.scaling.receptionist.code.paired_pitch_probe "$run" --endpoint 12000 --compare-endpoints
```

The fitter saves optimizer state every 500 updates and inference weights every 3,000. The new endpoint replays the 90 recorded caller questions under seven handbook conditions with the active listener, retrieval and reader.

## Training the acoustic difference between statements and questions

The follow-up starts from the expanded 12,000-step voice. It uses 144 new pairs, each spoken as a statement and an echo question by the same teacher. Half contain room digits and half use ordinary confirmation phrases. The 72 development pairs use separate sentence forms and development-only room values. Both training arms rehearse canonical factual replies and the longer training sentences. [Training recordings](../../../datasets/receptionist-v1/meridiem-v2/train-confirmation-contours.jsonl) · [Held-out recordings](../../../datasets/receptionist-v1/meridiem-v2/development-confirmation-contours.jsonl)

Both arms update only the existing projection that feeds Mimi’s seven acoustic codebooks. They run at the voice’s predicted phone durations. For each generated frame, the teacher target is the sum of its seven reference code vectors at the corresponding position within the same phone. A second term limits drift from the parent on factual replies. The contrast arm also learns the difference between the reference question and statement at four aligned frames near the end of the spoken words. This loss acts on continuous projections. The evaluation quantizes them and measures pitch and intelligibility on the decoded audio. [Objective and fixed endpoint](data/confirmation-contours.json) · [Trainer](code/confirmation_fit.py)

Both fits completed 8,000 updates on the laptop, with 344,512 trainable parameters each. The three endpoints emitted identical first-stream codes and durations on all 144 new development utterances. Whisper transcribed the waveforms generated by each voice. [Results, checkpoint identities and training curves](results/confirmation-contours.json)

| Development measure | Expanded parent | Absolute loss | With paired contrast |
| --- | ---: | ---: | ---: |
| Pitch direction on fresh qualified pairs /14 | 7 | 8 | 9 |
| Median pitch-contrast error on these pairs, semitones | 2.97 | 3.04 | 2.56 |
| Pitch direction on earlier qualified pairs /12 | 5 | 5 | 7 |
| Exact transcripts on fresh confirmations /144 | 77 | 78 | 82 |
| Correct room digits on fresh confirmations /72 | 71 | 72 | 72 |
| Exact transcripts on longer factual replies /96 | 73 | 76 | 72 |
| Correct values on longer factual replies /96 | 95 | 94 | 95 |
| Exact familiar replies /51 | 50 | 50 | 50 |

Only 14 of the 72 new pairs had a change of at least one semitone in the same direction in both the clean reference and its Mimi reconstruction. Ten had a more rising question and four had a more falling question. The contrast fit recovered six rises and three falls. Always predicting a rise would score 10/14. Against the matched training control, the fit gained three previously missed directions and lost two. These small counts leave the size of a general intonation benefit uncertain.

Across all 72 new pairs, we measured how well the seven selected acoustic codes reproduced the teacher’s change at the four aligned terminal frames. Summed absolute error divided by summed absolute teacher contrast was 1.117 for the parent, 1.100 for the control and 1.069 for the paired loss. Predicting zero difference gives 1.000 on this measure. On the earlier rough-sounding room-number sentence the aligned spectral error was 3.16, 3.29 and 3.23 dB respectively. The earlier listener preferred active candidate 05 on both blind clips and heard 386 on both versions of the second clip. Human texture preference for these new endpoints remains unmeasured. [Acoustic measurements](results/confirmation-contours.json) · [Earlier listening key and verdict](results/voice-review-05.json)

The paired loss gained four exact longer sentences relative to the parent and lost five. All three voices produced the trained abstention correctly. The paired fit missed the registered 73-sentence floor by one, so this study ended at the isolated speech evaluation. Candidate 05 remains the active voice.

### Reproduction

```bash
python -m experiments.scaling.receptionist.code.confirmation_data
run=runs/receptionist-confirmation-contours-01
python -m experiments.scaling.receptionist.code.confirmation_review "$run" parent
for arm in absolute contrast; do
  python -m experiments.scaling.receptionist.code.confirmation_fit "$run/$arm" "$arm"
  python -m experiments.scaling.receptionist.code.confirmation_review "$run" "$arm"
done
python -m experiments.scaling.receptionist.code.confirmation_review "$run" codes
python -m experiments.scaling.receptionist.code.confirmation_review "$run" compare
```
