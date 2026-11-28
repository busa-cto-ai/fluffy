# When should the receptionist look up a schedule?

The receptionist used to submit a lookup at each detected turn ending. It consequently gave a factual time to all six recorded English callers who used words such as “open” or “hours” in unrelated requests. The controlled study added an optional 12,609-parameter binary head on the frozen speech listener. The head sees the acoustic states available at the endpoint. Accepting submits the existing retrieval job. Rejecting cancels stale work and produces silence. A production receptionist would also need a response policy for out-of-scope requests. [Original behavior](results/recorded-fields-dstc11-lexical-office-grace2.json) · [Action implementation](code/schedule_gate.py)

## Callers and evidence

- Two hours requests and six unrelated requests come from the human-verbatim DSTC11 development release. People read these dialogue turns aloud. The release supplies no speaker identity here. The six controls include “I'm open to suggestions.” They receive credit for withholding an irrelevant lookup. [Pinned inputs](../../../datasets/receptionist-v1/dstc11-fields.json) · [Publisher's release](https://storage.googleapis.com/gresearch/dstc11/dstc11_20221102a.html)
- HarperValleyBank supplies 36 short telephone questions from 36 callers, 11 longer hours requests from six additional callers, and 19 social controls. The six additional callers each have one designated primary recording. We report the cohorts separately. Neither source search produced a clear paired human opening-only and closing-only panel. [Short requests](../../../datasets/receptionist-v1/harper-hours.json) · [Long requests](../../../datasets/receptionist-v1/harper-introduced.json) · [Social controls](../../../datasets/receptionist-v1/harper-social.json)
- At the same caller recording, we change the handbook five ways. The first edition gives two times. The second changes both. Two further editions withdraw one field apiece. The fifth empties the directory. A request for both requires both authoritative spans or a spoken abstention. A single-field request may still use its surviving span. We score the field, source, revision, spans, spoken values, abstention and timing. Silence on a genuine question earns no abstention credit. [Edition builder and scorer](code/recorded_fields.py)
- The 47 telephone recordings share one office and the same five editions to isolate differences in the input speech. In a separate scope control, four synthetic recordings request one field at an office, clinic or library. Each fixture installs the five edits at the requested site. Learned routing passed 4/4 across all edits. Forcing every request to the office passed only the two office recordings. These four fixtures test plumbing. The human samples establish neither named-site routing nor single-field accuracy. [Learned routing](results/recorded-fields-synthetic-lexical-native-grace2.json) · [Forced office](results/recorded-fields-synthetic-lexical-office-grace2.json)

## Training and dispatch

The first two heads each received 6,000 updates on the same positive request sets and English narration. Both used 96 new English control recordings from six synthetic American-English input voices, each replayed in two channel conditions. One head also used human telephone sign-offs. The 37 admitted recordings came from 11 speakers outside the telephone evaluation cohorts. Two clips yielded multiple or missing endpoints. The remaining 35 split into 32 fit and three calibration examples. Training supplied binary actions. All handbook values entered through READ. The output voice, reader, listener backbone and context budgets stayed fixed. [Training design and checkpoints](results/recorded-fields-action-training.json) · [Disjoint caller manifest](../../../datasets/receptionist-v1/harper-dispatch-controls.json)

Starting from the same telephone-sign-off checkpoint, two further fits each received 6,000 updates. The continued fit retained the narrower positive mix. The rehearsed fit also sampled earlier and longer single-field training questions, with identical negative minibatches, learning-rate schedule and seed. The operating threshold for each fit came from the original positive calibration populations. These are development comparisons with one seed per pair. [Matched fits](results/recorded-fields-action-rehearsal.json)

| Training | Short human hours requests accepted /36 | Introduced human hours requests accepted /11 | Synthetic single-field requests accepted /100 | Human sign-offs incorrectly accepted /19 |
|---|---:|---:|---:|---:|
| Scripted negatives | 27 | 2 | 4 | 1 |
| Also train on telephone sign-offs | 21 | 3 | 1 | 1 |
| Continue same mix | 24 | 3 | 1 | 1 |
| Rehearse single-field requests | 31 | 8 | 24 | 1 |

These counts measure at least one lookup across each endpoint sequence. A lookup may select the wrong field or lead to a wrong spoken answer. After rehearsal, 76 of 100 legitimate synthetic single-field requests still received no lookup. The gate remains opt-in. [Scripted](results/recorded-fields-action-detection-scripted.json) · [Telephone](results/recorded-fields-action-detection-telephone.json) · [Continued](results/recorded-fields-action-detection-continued.json) · [Rehearsed](results/recorded-fields-action-detection-rehearsed.json)

On the six unrelated DSTC11 recordings both first-stage heads suppressed all six lookups. The telephone head also suppressed both full-hours questions. After rehearsal, Fluffy accepted both genuine questions but reopened lookups for five unrelated requests and spoke a time on three. Neither genuine question produced the correct complete spoken answer across all editions. Silence on social sign-offs transferred better. The rehearsed head stayed silent through every edition for 18/19 sign-offs. [First-stage telephone results](results/recorded-fields-action-telephone-dstc11.json) · [Rehearsed results](results/recorded-fields-action-rehearsed-dstc11.json) · [Human sign-offs](results/recorded-fields-action-rehearsed-social.json)

At a common logit threshold of zero, rehearsal accepted 15/100 single-field requests versus 1/100 for continued training. Its fitted threshold admitted another nine. Across the 1,900 pairings of a single-field question with a social sign-off, the continued head ranked the question higher 1,675 times and the rehearsed head did so 1,464 times. The increase in accepted questions therefore establishes a change in operating behavior. The pairings reuse the same 119 recordings. [Thresholds and ranking counts](results/recorded-fields-action-thresholds.json)

## Grounding and spoken abstention

With the office supplied and a 480 ms endpoint, the rehearsed gate yielded the correct field, source revision and spans on all five editions for 17/36 short and 5/11 introduced requests. Requiring exactly one lookup after the annotated question end retained 17 and four respectively. On an empty directory it audibly abstained on 31/36 and 8/11. The other callers received silence. Under the revised, fully supported edition it both selected and spoke the right values on 17/36 and 5/11. Under the current edition all complete replies missed the two-value transcript check described below. Across 195 comparisons where both runs generated the same single speech plan, the rehearsed gate and unconditional dispatch produced byte-identical active audio. [Five-edition grounding and waveform audit](results/recorded-fields-grounding-audit.json)

## Endpoint timing

We sent the same four human recordings through the Chromium microphone worklet under three policies. All three sessions captured the expected input hashes and played the introduced branch-hours answer with both revised times. On “I'm open to suggestions,” unconditional dispatch and the rehearsed gate played the office opening time. The telephone gate remained silent. On “could you give me their hours of operation?” the first two played only the opening time and the telephone gate remained silent. On the final unrelated request the rehearsed gate issued two lookups yet played no audio. Each session ran 718 frames with contiguous capture and zero missed playout slots. One unconditional-dispatch compute tick exceeded 80 ms. [Unconditional trace](results/recorded-fields-action-browser-always.json) · [Telephone gate](results/recorded-fields-action-browser-telephone.json) · [Rehearsed gate](results/recorded-fields-action-browser-rehearsed.json)

With lookup enabled on every endpoint, 480 ms and 960 ms of quiet each yielded 18/36 short calls with the correct field, source, revision and spans on all five editions. Median lookup delay after the annotated question end rose from 410 to 890 ms among recordings with one lookup. On the 11 longer calls, three passed those grounding criteria with one timely lookup under either timer. The full original caller tracks contained eight matched internal pauses of at least 320 ms during hours requests. Two reached 480 ms and none reached 960 ms. All 40 matched boundaries between caller turns with an intervening agent reply exceeded both thresholds. Those gaps had a median duration of 8.92 seconds. Short, closely spaced independent turns are underrepresented in this control. The earlier spontaneous-dialogue panel measured an actual increase in merged turns at 960 ms. [Native silence measurements](results/recorded-fields-native-pauses.json) · [Spontaneous dialogue](turn-completion.md)

## What the voice actually said

One shared office schedule exposes a transcription ambiguity. The reader selected **6:05 p.m.** With the opening time of 7 a.m. before it, Whisper transcribed the generated closing as “6 or 5 p.m.” The identical closing samples cut from that waveform transcribed as “6.05 p.m.” The full reference voice and its frozen Mimi reconstruction also transcribed correctly. Resetting Mimi between clauses or adding 160 ms at the reset left the full Fluffy transcript ambiguous. Changing the opening to 11:30 a.m. restored the correct full transcript using the same closing codes. The study retains the failed full-reply score. Reusing that waveform across callers repeats one disputed realization. Human intelligibility of this clock phrase is unmeasured. [Transcripts, code hashes and pitch measures](results/recorded-fields-voice.json)

The blind room-number results are a separate human judgment. One listener preferred candidate 05 on both sentences and heard room 386 in both voices. The prior reference-code substitutions implicated the seven acoustic codebooks collectively. This later challenger failed to improve listener preference. Candidate 05 stays active. [Listening record](results/voice-review-05.json)

## Reproduce or add caller recordings

Use the environment, released checkpoints and state banks from the [telephone listener setup](telephone-listener.md#reproduce). DSTC11 preparation uses FFmpeg, fsspec with HTTP support and h5py. Training uses the repository's local teacher for synthetic callers. Browser replay uses the [local Chromium setup](README.md#browser-playout).

```bash
pkg=experiments.scaling.receptionist.code
run=runs/receptionist-recorded-fields-01
mkdir -p "$run"
python -m datasets.review.dstc11_fields
python -m "$pkg.dispatch_data" synthetic
python -m "$pkg.dispatch_data" native
python -m "$pkg.dispatch_fit" "$run" prepare
python -m "$pkg.dispatch_fit" "$run" fit
python -m "$pkg.dispatch_rehearsal" "$run"
for grace in 2 8; do python -m "$pkg.recorded_fields" "$run" telephone lexical --grace "$grace"; done
for arm in original lexical; do python -m "$pkg.recorded_fields" "$run" dstc11 "$arm"; done
for scope in native office; do python -m "$pkg.recorded_fields" "$run" synthetic lexical --scope "$scope"; done
for arm in scripted telephone; do python -m "$pkg.dispatch_review" "$run" "$arm" dstc11 social synthetic telephone; done
for arm in continued rehearsed audit; do python -m "$pkg.recorded_audit" "$run" "$arm"; done
python -m "$pkg.dispatch_thresholds" "$run"
for arm in always telephone rehearsed; do python -m "$pkg.dispatch_browser" "$run" "$arm"; done
python -m "$pkg.recorded_pauses"
python -m "$pkg.recorded_voice" "$run"
```

To collect human opening-only, closing-only, correction and routing requests, run `python -m experiments.scaling.receptionist.code.caller_recording --port 9047` and open the local recorder. Each participant can preview and accept eight English takes. A browser profile retains its pseudonym. Accepted WAVs and hashes stay under the ignored `work/receptionist/recorded-fields/callers/` directory. Use a separate browser profile for a second participant. Replay accepted takes with `python -m "$pkg.recorded_fields" "$run" local lexical --scope native` and repeat with `--scope office` for the forced-branch control. The optional gate can be evaluated with `python -m "$pkg.recorded_audit" "$run" rehearsed --local`. All registered takes are development-only. [Recorder and admission checks](code/caller_recording.py)
