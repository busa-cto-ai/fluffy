# Finding a spoken weekday and deciding when the caller has finished

The earlier listener recovered 11 missed weekdays when given the approximate word interval. A fixed window also worked on that question pattern. This study moves the phrase “on Monday” or its equivalent within the same sentence and measures the room number or time that reaches the caller. [Earlier intervention](weekday-speakers.md) · [Training and evaluation protocol](data/weekday-spotter.json)

## Acoustic comparison

At every 80 ms tick, the two new detectors receive candidate 05’s frozen 192-dimensional projection of the Mimi features. A causal convolution sees the current projection and its four predecessors. It assigns a score to each weekday. At the end of the turn, log-sum-exp across valid ticks yields five weekday logits. The service and requested field continue to use the existing temporal Transformer. All 33,221 added parameters belong to the weekday detector. [Network](code/callers.py) · [Serving path](code/session.py)

Each detector ran for 6,000 updates from the same initialization with the same 270 training recordings and 4,325 earlier first- and second-turn rehearsal tracks. One used utterance labels alone. The other also rewarded high scores inside 191 fully visible, teacher-timed weekday intervals. Both use microphone audio alone at inference. We evaluated the fixed endpoints. An independent rebuild reproduced all 57 listener checkpoint tensors exactly for each endpoint. [Feature extraction](code/spotter_features.py) · [Checkpointed training](code/spotter_train.py)

Two held-out synthetic callers each spoke five weekdays in three requests, with the weekday first, between clauses, or last. Each triple uses the same words and handbook. For example, “On Monday I'm visiting the office and I'd like to know the room number” becomes “I'm visiting the office on Monday and I'd like to know the room number.” Whisper recognized the intended weekday on all 90 incoming recordings. The three service/field pairings cover office rooms, clinic opening times and library closing times. [Recording manifest](../../../datasets/receptionist-v1/development-weekday-position.jsonl)

| Listener | Earlier difficult recordings | Earlier first/second-turn controls | New position recordings |
| --- | ---: | ---: | ---: |
| Candidate 05 | 37/48 | 358/360 | 64/90 |
| New detector, utterance labels | 48/48 | 360/360 | 64/90 |
| New detector, additional word timing | 48/48 | 360/360 | 63/90 |

All three listeners recognized every weekday on the 45 new recordings that the default endpoint treated as a single turn. All weekday errors occurred among the 45 recordings split into two turns. Whisper’s entire estimated word interval lay within the final turn on only 24/90 recordings. That subset is too selective to estimate localization accuracy across all three positions. [Listener scores and eligible intervals](results/weekday-spotter-listener.json)

## End-of-turn comparison

We introduced the endpoint comparison after observing the splits. The default treats four consecutive quiet frames as the end of a request. The follow-up waits for six. If the caller resumes during the extra 160 ms, the listener retains the preceding clause. On a completed turn it drops the two extra trailing frames before classification. Interruption detection still operates on the first active input frame. The two settings therefore present identical listener inputs on an isolated, uninterrupted utterance that fits the buffer. [Streaming implementation](../../phase_b/b2_duplex/code/session.py)

Every row below replays the same 90 recordings under original, revised and empty handbooks. A paired value or sentence counts only when the output waveform transcribes correctly under **both** populated editions. The single-turn count uses actual lookup events. A second clause can cancel a lookup before a reply is published. [Matched traces and speech scores](results/weekday-spotter-endpoint.json)

| Listener and silence before decision | One lookup | Correct weekday | Correct source under both editions | Both spoken values | Both exact sentences | Spoken abstention on empty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Candidate 05, 320 ms | 45 | 64 | 62 | 51 | 47 | 90 |
| Utterance-trained detector, 320 ms | 45 | 64 | 62 | 52 | 48 | 90 |
| Word-timed detector, 320 ms | 45 | 63 | 62 | 52 | 48 | 90 |
| Candidate 05, 480 ms | 90 | 90 | 90 | 82 | 76 | 90 |
| Utterance-trained detector, 480 ms | 90 | 90 | 90 | 82 | 76 | 90 |

For candidate 05, extending the endpoint preserved the spoken value score on the 45 previously intact requests at 43/45. On the 45 previously split requests it rose from 8/45 to 39/45, with 33 gains and two losses. Nine of these 45 original-handbook recordings contained audible assistant output before the caller resumed. The last lookup arrived exactly two ticks later on every extended-endpoint replay. [Waveform, lookup timing and paired changes](results/weekday-endpoint-impact.json)

All eight remaining wrong requests at 480 ms interpreted the clinic’s **opening** time as its **closing** time. Every correctly interpreted request produced the correct spoken value under both editions. The six additional exact-sentence misses all came from the same line, “Please use room two nine three.” Whisper transcribed “room” as “ROM” and preserved the digits. This comparison used the same trained voice for every condition. [Request errors and transcribed replies](results/weekday-spotter-endpoint.json)

On “I'm visiting the clinic on Thursday and I'd like to know the opening time,” candidate 05 opened the correct source under both endpoint settings. The shorter setting classified the final clause as Monday and spoke 7:40 a.m. The longer setting retained Thursday and spoke 9:20 a.m. Replacing only the handbook changed the latter answer to 12:50 p.m. Both settings said “I don't know” when the catalogue was empty. The recording ID is `position-1-3-1-af_sarah`.

## Pauses within and between requests

The pause control holds the gap duration fixed across two different caller intentions. Each of the same two voices either pauses inside a Friday room request or finishes a Monday request and begins a separate Friday request. At 320 and 400 ms, the four-tick setting splits both kinds of speech. The six-tick setting joins both. Across five imposed gaps per voice, extending the endpoint recovered the intended number of turns on 6/10 within-question trials, up from 2/10. It preserved two distinct requests on 4/10 trials, down from 8/10. These are streaming lookup decisions on edited recordings. [Inputs, observed weekday sequences and requested replies](results/weekday-pause-control.json)

## Interrupting an audible answer

In four paced Chromium trials, two recorded callers began asking for Friday’s room while Monday’s answer was audible. With the 480 ms endpoint, candidate 05 stopped the old audio after 57.83 and 20.71 ms. The utterance-trained detector stopped it after 57.83 and 31.67 ms on the same inputs. Both listeners retrieved the correct edition and switched from planned room 376 to spoken room 293. Whisper transcribed the replacement as “Please use ROM 293” all four times. Capture was contiguous and playout missed zero slots. One compute tick with the trained detector exceeded 80 ms. These trials used injected recordings on the browser clock. A spontaneous caller can choose a different pause or interruption point. [Candidate 05 playout](results/weekday-spotter-browser-parent-grace2.json) · [Trained listener playout](results/weekday-spotter-browser-utterance-grace2.json)

## Reproduction

Start from the local Mimi, candidate 05 and Kokoro weights and the weekday study’s training-word alignment. Use the local teacher environment for the first command. Use the speech training environment for the rest.

```bash
pkg=experiments.scaling.receptionist.code
run=runs/receptionist-weekday-spotter-rebuild
python -m "$pkg.weekday_speakers" position
python -m "$pkg.spotter_features" "$run" fit rehearsal diagnostic retention position
python -m "$pkg.spotter_train" "$run"
python -m "$pkg.spotter_score" "$run" annotate
python -m "$pkg.spotter_score" "$run" inspect
for arm in parent utterance word_timed; do
  python -m "$pkg.spotter_score" "$run" "$arm"
done
for arm in parent utterance; do
  python -m "$pkg.spotter_score" "$run" "$arm" --grace
done
python -m "$pkg.spotter_score" "$run" speech
python -m "$pkg.spotter_score" "$run" speech --grace
python -m "$pkg.spotter_endpoint" "$run"
python -m "$pkg.weekday_pause_control" "$run"
# With Playwright available to Node (via NODE_PATH for a cached installation)
python -m "$pkg.spotter_score" "$run" parent --grace --browser
python -m "$pkg.spotter_score" "$run" utterance --grace --browser
```
