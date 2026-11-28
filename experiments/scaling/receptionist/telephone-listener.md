# Understanding spoken requests for both business hours

Does training on the way people ask for hours help the receptionist answer a recorded caller? We changed only the 12,609-parameter readout that selects a complete schedule. Every answer value came from the handbook supplied at inference. All three runs started with the same listener, used the same seed and took 6,000 further AdamW updates, saving every 500. Candidate 05 provided the single English output voice throughout. [Trainer and freeze check](code/telephone_fit.py) · [Checkpoints and input digests](results/telephone-listener-training.json)

## What the listener heard

- **Continued training** repeated the earlier synthetic questions and single-field rehearsal. The original listener had already trained for 6,000 updates.
- **Conversational wording** replaced part of that batch with requests from 81 human-authored Taskmaster restaurant turns and 12 authored contrasts. Each was newly spoken by two of six American-English synthetic caller voices. The 186 recordings supplied 367 usable wideband or telephone-filtered examples. We reserved 26 other Taskmaster questions plus 10 contrasts in two different synthetic voices. Conversation IDs and normalized texts were disjoint across these splits. [Reviewed source turns](../../../datasets/receptionist-v1/taskmaster-hours.json) · [Source corpus and attribution](https://github.com/google-research-datasets/Taskmaster/blob/d92cb6af3005f1dc09c39e75e7daf4a04905e00b/TM-2-2020/README.md)
- **Wording plus audiobook speech** used the same request batches and an auxiliary loss for distinguishing the spoken word “hours” from examples containing “hour,” “our” or “ours.” From 44 selected LibriSpeech training recordings, 29 from 26 readers passed the pronunciation and endpoint checks in at least one channel. Their 55 channel examples trained the shared attention pool and first classifier layer. The auxiliary output was discarded. Whisper-small.en checked source audio and later scored output audio. The serving listener receives audio alone. [Audiobook selection](../../../datasets/receptionist-v1/librispeech-hours.json) · [Preparation](code/telephone_states.py)

The original development panel has one real English HarperValleyBank caller per recording. A separate panel retains self-introductions and pauses in eleven requests from six additional callers. The first listed recording per additional speaker is the primary comparison. No Harper audio entered training. Nineteen social turns from the original callers and seven held-out audiobook duration statements test mistaken requests for both times. Genuine telephone requests for just opening or just closing remain a data gap. [Additional requests](../../../datasets/receptionist-v1/harper-introduced.json) · [Social controls](../../../datasets/receptionist-v1/harper-social.json)

## Request recognition

A positive requires exactly one detected endpoint selecting both hours. A false activation counts any endpoint that selected both. Each training condition used the same zero-logit threshold.

| Listener | Telephone callers / 36 | Same 36 scripts, synthetic voice | Additional requests / 11 (primary / 6) | Social false activations / 19 | Narration false activations / 7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 8 | 30 | 0 (0) | 0 | 0 |
| Continued training | 8 | 30 | 0 (0) | 0 | 0 |
| Conversational wording | 12 | 30 | 3 (2) | 1 | 2 |
| Wording plus audiobook speech | 18 | 32 | 4 (2) | 1 | 1 |

All four listeners recognized the requested single field on 91/100 older synthetic controls, with zero activations for both. Performance varied with wording. On 52 new, telephone-filtered Taskmaster recordings, all three further-trained listeners selected the exact field on 34, 33 and 33 respectively. On 20 separately authored telephone contrasts the counts were 8, 11 and 5. The audiobook arm misread “no thank you” as a request for hours. The social control tests this one gate. [Original](results/telephone-listener-original.json) · [Continued](results/telephone-listener-continued.json) · [Wording](results/telephone-listener-wording.json) · [Audiobook auxiliary](results/telephone-listener-lexical.json)

## From caller audio to the spoken answer

Each recording ran under four editions of the same handbook. The first supplied both times. The next two independently withdrew opening or closing while leaving their digits visible. The fourth had an empty directory. A complete pass requires one answer per edition, the expected source and revision, exact evidence spans for both fields (including missing spans), and the correct audible times or abstention. Whisper-small.en transcribed the rendered PCM. The comparison reuses the previous field-binding reader throughout. It estimates performance on these development recordings with a single training seed. [Edition generator](code/binding_human.py) · [Replay and scoring](code/telephone_replay.py)

The main comparison supplied the office identity from outside the listener. Fluffy inferred the requested fields, selected the handbook, read its current revision and rendered the answer. The schedule values varied across recordings. The paired recordings let us distinguish learning the request from remembering the answer.

| Listener with office supplied | All four editions, original 36 | All four, additional 11 | All four with one timely lookup, additional 11 | One timely lookup, primary 6 |
| --- | ---: | ---: | ---: | ---: |
| Original | 8 | 1 | 0 | 0 |
| Conversational wording | 12 | 5 | 3 | 2 |
| Wording plus audiobook speech | 18 | 6 | 3 | 2 |

The last two columns additionally require exactly one lookup per edition, after the publisher's annotated end of the caller's request. All 18 original-panel successes met this stricter test. On the additional panel, two correct answer sequences each involved an extra lookup during the introduction. On another recording the audiobook listener started a lookup at 1.04 s and the labeled request ended at 4.23 s. The answer happened to be right. Independent Whisper word timing frequently extends the last word into the appended digital silence, so the timing score uses the source turn boundary. [Lookup timing and exceptions](results/telephone-listener-timing.json) · [Paired gains and losses](results/telephone-listener-audit.json)

The audiobook listener preserved all eight earlier successful callers and added ten. For one newly understood caller the previous listener said only “We close at 3:10 p.m.” The new one said “We open at 7 a.m. We close at 3:10 p.m.” With the closing time withdrawn it said “I don't know.” All 47 empty directories produced audible abstention. [Previous answer](../../../runs/receptionist-field-binding-01/telephone-withdrawals/factored/0ade4b6adcf941f0-current.wav) · [Both times](../../../runs/receptionist-telephone-listener-01/spoken/lexical/scoped/human/0ade4b6adcf941f0-current.wav) · [Closing withdrawn](../../../runs/receptionist-telephone-listener-01/spoken/lexical/scoped/human/0ade4b6adcf941f0-closing-withdrawn.wav) · [36-caller results](results/telephone-spoken-lexical-human-scoped.json) · [Eleven additional requests](results/telephone-spoken-lexical-introduced-scoped.json)

With site selection entirely acoustic, the audiobook listener selected the expected office source on 6/36 current editions. Only 1/36 original and 2/11 additional recordings passed all four editions. Neither of the additional successes met the single timely lookup criterion. A caller asking about “my local branch” does not distinguish among the model's office, clinic and library sites. A deployment needs its configured branch identity or an explicit clarification. [Original panel with learned site](results/telephone-spoken-lexical-human-native.json) · [Additional panel with learned site](results/telephone-spoken-lexical-introduced-native.json)

## What reached browser playback

The first two primary recordings in manifest order each repeated four times in one Chromium session with the office supplied. The audio worklet captured identical input bytes for every repetition. After the first edition, both callers heard “We open at 7:40 a.m. We close at 4:30 p.m.” Each then heard “I don't know” under both withdrawals and the empty directory. All eight turns passed the audio and evidence check. The first caller triggered one timely lookup on each turn. The second triggered two, at 3.28 and 7.20 seconds, even though only the final answer reached playback. Across 1,480 frames, both sessions had contiguous capture, zero missed playout slots and zero compute ticks over 80 ms. These measurements used recorded microphone input on the laptop. [Paced playout, per-turn lookups and checkpoint hashes](results/telephone-browser-lexical.json)

## Output voice and prosody

On 150 editions the original and audiobook listeners produced the same single utterance. All 150 matched sample for sample after trimming digital silence. Among correctly grounded full schedules, 19 distinct pairs of times had exact whole-sentence transcripts. Measured against one new full-sentence Kokoro `af_heart` reference for each pair, the median speech duration ratio was 1.23 and the median pitch-contour correlation was 0.27. The duration measure spans first to last audible speech and includes internal pauses. Both sentences were spoken in one reference rendering. In Fluffy the voice plans the two clauses separately. The reference comparison measures timing and pitch. The blind preference for candidate 05 on both room-number pairs remains the perceptual evidence about roughness. [Waveform and reference audit](results/telephone-listener-audit.json) · [Listening verdict](results/voice-review-05.json)

## Reproduce

Use the local receptionist environment and the original hours and field-binding checkpoints. Fetch the reviewed Taskmaster release and render the inputs with the local Kokoro teacher dependencies. Use the local Playwright/Chromium setup for the paced replay. The Harper commands verify published audio against the tracked manifests. LibriSpeech comes from the project's pinned English candidate pool. [Browser prerequisites](README.md#browser-playout) · [Earlier listener setup](human-hours.md#reproduction) · [LibriSpeech preparation](../../../datasets/librispeech/README.md)

```bash
mkdir -p work/receptionist/taskmaster-2
curl -fL --retry 2 https://raw.githubusercontent.com/google-research-datasets/Taskmaster/d92cb6af3005f1dc09c39e75e7daf4a04905e00b/TM-2-2020/data/restaurant-search.json -o work/receptionist/taskmaster-2/restaurant-search.json
python -m datasets.review.harper_hours
python -m datasets.review.harper_introduced
python -m datasets.review.harper_controls
pkg=experiments.scaling.receptionist.code
run=runs/receptionist-telephone-listener-01
for part in fit development; do
  python -m "$pkg.telephone_data" "$part" || exit 1
done
for part in fit development lexical; do
  python -m "$pkg.telephone_states" "$run" "$part" || exit 1
done
python -m "$pkg.telephone_fit" "$run"
for part in states original continued wording lexical; do
  python -m "$pkg.telephone_eval" "$run" "$part" || exit 1
done
python -m "$pkg.telephone_replay" "$run" original human introduced
for arm in wording lexical; do
  for mode in scoped native; do
    python -m "$pkg.telephone_replay" "$run" "$arm" human introduced --mode "$mode" || exit 1
  done
done
python -m "$pkg.telephone_audit" "$run"
python -m "$pkg.telephone_timing" "$run" bounds
python -m "$pkg.telephone_timing" "$run" audit
python -m "$pkg.telephone_browser" "$run" lexical
```
