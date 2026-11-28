# When should the receptionist answer?

A 320 ms pause can separate two requests or divide one question in half. We gave the receptionist a learned decision at that point. It can answer immediately or wait up to 160 ms longer. We evaluated its decision on spoken handbook requests and on spontaneous English dialogue. [Earlier fixed-timer comparison](weekday-position.md)

## What the gate can hear

The gate uses microphone frames through the last voiced frame. At a pause, the frozen listener supplies its three attention-pooled speech states and the final temporal state. A 769-parameter linear head predicts completion from those four vectors. The four quiet frames trigger the decision and are excluded from the classifier input. A two-parameter comparison head sees only elapsed utterance duration. If speech resumes during a hold, the session keeps the earlier clause. Interruption detection still runs on the first active frame. [Gate](code/turn_completion.py) · [Duplex session](code/session.py)

We took 675 English caller recordings from two training splits. The recordings contained 101 natural internal pauses lasting at least 320 ms. Internal boundaries supplied hold labels. Complete questions and their final clauses supplied commit labels. We split by script before fitting either head. Each received the same balanced batches for 4,000 updates and saved a checkpoint every 500. On the calibration scripts the selected acoustic head recognized 21/21 holds and 135/135 commits. Duration alone recognized 12/21 and 132/135. The calibration speakers and templates belong to the training corpus. [Protocol](data/turn-completion.json) · [Training counts and curves](results/turn-completion-training.json)

## Does the decision change the spoken fact?

Two held-out synthetic callers asked 90 questions. On each recording we changed the handbook from original to revised to empty. All four policies used candidate 05’s listener, retrieval, reader and single English voice. A correct paired value requires the expected value in the transcribed waveform under both populated editions. [Matched spoken scorecard](results/turn-completion-spoken.json)

| Policy | Internal pauses kept, of 45 | Finished questions committed at 320 ms, of 90 | Both spoken values, of 90 | Both exact sentences, of 90 |
| --- | ---: | ---: | ---: | ---: |
| Fixed 320 ms | 0 | 90 | 51 | 47 |
| Fixed 480 ms | 45 | 0 | 82 | 76 |
| Duration gate | 0 | 90 | 51 | 47 |
| Acoustic gate | 38 | 87 | 80 | 74 |

Every policy produced an audible abstention on all 90 empty handbooks. At four and five quiet frames we also tested the same two voices pausing within a Friday question or between complete Monday and Friday questions. The acoustic gate recovered the intended sequence on 4/4 trials of each type. Fixed 320 ms separated all four pairs and split all four unfinished requests. Fixed 480 ms kept all four unfinished requests and merged all four pairs. These eight trials reuse two voices and deliberately edited gaps. [Controlled lookup sequences](results/turn-completion-pause-control.json)

## Spontaneous conversation

The reviewed HCRC Map Task dialogue `q1ec1` contains two people giving and following map directions. We kept the original gain and stereo clock, resampled both channels causally from 20 to 24 kHz and ran the same session state machine. We matched both ends of an acoustic pause to adjacent timed words on the same speaker’s channel. Different annotated utterance IDs mark a boundary. Matching IDs mark a within-utterance pause. This proxy measures continuity in the corpus annotations. A receptionist caller’s intention to yield the floor still requires a live judgment. [Reviewed source](../../../datasets/review/first-fit.json) · [Scoring code](code/completion_conversation.py)

At a two-frame alignment tolerance, 80 of 176 detected pauses matched adjacent annotated words. There were 47 within utterances and 33 between them. The acoustic gate at its 480 ms ceiling preserved 5/47 within-utterance pauses and separated 32/33 utterance boundaries. The fixed 480 ms timer preserved 7/47 and separated 32/33. Of the 19 matched boundaries from the follower, the gate committed only one at 320 ms. Forty within-utterance pauses reached or exceeded the 480 ms limit. At a tighter one-frame tolerance, 47 candidates qualified and the acoustic gate preserved 2/26 within-utterance pauses. [Participant-level results](results/turn-completion-conversation.json)

We then replayed the entire dialogue at longer deadlines. At 960 ms the fixed timer preserved 32/47 within-utterance pauses and separated 31/33 boundaries. The acoustic gate preserved 22/47 and separated 32/33. Correctly separated boundaries took an average of 840 ms with the gate and 960 ms with the fixed timer, measured from the last active frame. [Exploratory deadline sweep](results/turn-completion-wait-sweep.json)

## Confirmation on two more conversations

We selected `q2ec1` and `q3ec1` before scoring. They cover about 15 minutes, two different maps and four new participants. With a ±160 ms annotation tolerance, 227 of 343 detected pauses matched words on both sides. Three participants contributed 107, 50 and 70 matches. The fourth, the `q3ec1` direction giver, had one detected pause and zero matches. On that channel even the first percentile of 80 ms frame RMS was 0.0073 at the original sampling rate, above the live detector’s 0.006 speech threshold. The experiment therefore has no scored evidence about end-of-turn decisions for that speaker. [Pinned sources](../../../datasets/review/map-task-endpoints.json) · [First recording](results/turn-completion-q2ec1.json) · [Second recording](results/turn-completion-q3ec1.json)

| Policy | Within-utterance pauses kept, of 91 | Utterance boundaries separated, of 136 | Mean decision time on correctly separated boundaries |
| --- | ---: | ---: | ---: |
| Fixed 320 ms | 0 | 136 | 320 ms |
| Fixed 480 ms | 25 | 132 | 480 ms |
| Duration gate, 480 ms limit | 15 | 136 | 392 ms |
| Acoustic gate, 480 ms limit | 15 | 134 | 417 ms |
| Fixed 960 ms | 62 | 114 | 960 ms |
| Acoustic gate, 960 ms limit | 39 | 122 | 687 ms |

Doubling the fixed wait preserved 37 additional internal pauses and merged 18 additional utterance boundaries. The acoustic gate’s advantage over duration on the synthetic receptionist questions did not carry over to this sample. At the 480 ms limit both gates kept 15 internal pauses, and duration alone separated two more boundaries. At ±80 ms tolerance the two gates kept 13 and 12 of 76 internal pauses respectively and separated 113 and 115 of 115 boundaries. Keep the acoustic gate opt-in. A deployment decision needs microphone recordings of real receptionist requests with labeled hesitations and corrections, including channels with background noise.

## Audible interruption in a paced browser

Two prerecorded English callers asked for Monday’s office room and interrupted the audible answer with a request for Friday’s room. Chromium captured both inputs without missing samples. Fluffy opened the intended edition and planned room 376 followed by room 293 on both calls. Playback of the first answer stopped after “Please use,” 57 ms and 32 ms after the respective interruption onsets. Whisper transcribed both replacements as “Please use ROM 293.” Both room numbers in the replacements were correct, while both missed the exact-sentence criterion. Across 337 frames the browser recorded zero playout misses and zero server computation times above 80 ms. All four completed requests triggered the gate at 320 ms. These prerecorded interruptions exercise the full speaking path. A caller pausing mid-question at a real microphone remains a separate check. [Recorded playout and timing scorecard](results/turn-completion-browser-parent-completion-acoustic.json)

## Reproduction

Use the local speech environment and the existing receptionist media and weights. The conversation scorer also requires SciPy. The training run writes recoverable optimizer checkpoints and the selected endpoint heads under `runs/`.

```bash
pkg=experiments.scaling.receptionist.code
run=runs/receptionist-turn-completion-01
python -m "$pkg.completion_training" "$run" prepare
python -m "$pkg.completion_training" "$run" train
for arm in acoustic duration; do
  python -m "$pkg.completion_replay" "$run" "$arm"
done
python -m "$pkg.completion_replay" "$run" summary
python -m "$pkg.weekday_pause_control" "$run" --completion-study
python -m "$pkg.completion_conversation" "$run"
python -m "$pkg.completion_conversation" "$run" --sweep
for dialogue in q2ec1 q3ec1; do
  python -m "$pkg.completion_conversation" "$run" --dialogue "$dialogue"
done
python -m "$pkg.weekday_duplex" "$run" parent --completion "$run/acoustic/completion.pt"
```

For the live comparison, pass `--completion "$run/acoustic/completion.pt"` when serving the candidate 05 bundle. The browser saves playback and timing locally. The release uses its original endpoint unless the additional checkpoint is supplied.
