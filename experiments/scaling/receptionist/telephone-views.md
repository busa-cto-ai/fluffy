# Hearing which schedule fields a caller wants

With the office branch supplied, the existing listener retrieved the correct source and revision for each of 42 human telephone callers. All asked for both branch hours. On the current edition, 21 requests reached the reader as both fields, ten as opening only, eight as closing only and three as room. Changing the handbook preserved each caller's requested field. This study measures how many complete spoken answers are recoverable by changing that decision. [Baseline replays](results/schedule-voice-calls-parent.json)

The starting system here combines the experimental lexical telephone listener, the factored sentence reader and the candidate 05 output voice. The experiments use separate checkpoints under `runs/receptionist-telephone-views-01/`.

## Interventions

- **Supply the requested fields.** At each detected endpoint, give the real retrieval pipeline the label “both hours” while preserving the learned weekday, branch scope, revision, reader and voice. Replay each original recording under the same five editions as the baseline. An early endpoint, wrong span or unintelligible answer can still fail. This diagnostic uses the known request during evaluation.
- **Change the training audio.** Two continuations start from the same lexical listener and auxiliary word head. Each trains the 12,609-parameter complete-hours readout with the same 8,000 updates, seed, labels, sampling weights and rehearsal banks. For the new training comparison, the control repeats a telephone recording. The other arm also hears a version with altered playback speed, noise, gain and 8-bit µ-law quantization. Both use exactly the same eligible source/view pairs. Mimi, the causal speech encoder, single-field classifier, reader, voice and context budgets are fixed. The auxiliary word classifier is training-only. [Trainer](code/telephone_views_fit.py)
- **Measure transfer.** Use the fixed last checkpoint and zero-logit decision threshold. Score recorded callers, synthetic single-field requests, held-out conversational wording, sign-offs and narration. Then run SEARCH, READ and generated speech under current hours, revised hours, each single-field withdrawal and an empty directory. Each of the 42 callers gets an independently seeded handbook. Two human-verbatim DSTC11 hours requests and six unrelated turns provide a separate corpus check. [Input and replay evaluator](code/telephone_views_eval.py)

## Data

The 186 original English training recordings contain 93 wordings in six synthetic American-English caller voices. None of the 42 telephone evaluation callers enters either fit. Two perturbations per recording give 372 views. Playback rate ranges from 0.86× to 1.16×, gain from −10 to +3 dB and synthetic noise from 19 to 35 dB signal-to-noise ratio. Each modified view passes through an 8 kHz channel and returns to the 24 kHz input. Of those views, 357 produced one endpoint and 15 produced two. Training takes the intersection with original telephone recordings having one endpoint. Evaluation counts every endpoint outcome. All site-specific answer values are supplied at READ time. [English training inventory](../../../datasets/receptionist-v1/train-telephone-hours.jsonl) · [Channel transforms and audio hashes](results/telephone-views-data.json)

## What reached the caller

Both fits reached 8,000 updates. They used 351 matched channel views from 181 training recordings. A complete pass below requires the right requested fields, bound source and revision, exact authorized spans, and recognizable spoken values or abstention on all five editions. The timely count also requires exactly one lookup after the annotated request ending in each edition. Whisper small.en scores generated audio. The field intervention gives a diagnostic upper bound for this particular set of other frozen components.

| On 42 recorded callers | Starting listener | Repeat channel | Varied channel | Supply “both hours” |
|---|---:|---:|---:|---:|
| Both fields requested on every edition | 21 | 21 | 23 | 42 |
| Complete five-edition pass | 20 | 20 | 22 | 40 |
| Complete and timely | 19 | 19 | 21 | 39 |
| Audible abstention on empty directory | 42 | 42 | 42 | 42 |

Varying the channel gained three complete callers and lost one compared with the control. On 100 older synthetic single-field questions both trained heads preserved 91 exact field choices. On real telephone sign-offs, the repeated-channel head falsely selected both hours on 0/19 and the varied-channel head did so on 8/19. Within the same 19 caller recordings, the question ranked above its corresponding sign-off on 16 pairs for the repeat control and 10 for the varied channel. This drop persists when comparing scores before applying the decision threshold. Neither fit passed all five editions on either external DSTC11 hours question. Both dispatched a lookup on all six unrelated DSTC11 controls because the evaluated runtime dispatches at every endpoint. The complete-hours readout chooses the fields for that lookup. [Paired caller results](results/telephone-views-comparison.json) · [Repeat control](results/telephone-views-calls-repeat-channel.json) · [Varied channel](results/telephone-views-calls-varied-channel.json) · [Field intervention](results/telephone-views-calls-field-oracle.json)

Two Chromium sessions replayed a previous success and a previous failure selected before evaluating the new listener. The successful caller again received all five correct outcomes. For the other caller the model said “We close at 3:10 p.m.” when both times were requested. It said “I don't know” with the empty directory, while still labeling the request closing-only. Both sessions had contiguous capture, zero missed playout slots and zero compute ticks over 80 ms across 1,322 frames. [Browser captures and individual turns](results/telephone-views-browser-varied-channel.json)

## Where the reader abstained

Supplying both fields recovered 20 of the 22 baseline failures. The two remaining callers received “I don't know” on three supported editions. The office source and revision were correct, but the reader returned two null spans. Its every-weekday schedules permit the same answer Monday through Friday.

For each of the 168 nonempty editions, the frozen reader queried the complete passage bank with each of the five weekdays. The original weekday reproduced the spans recorded during the full audio replay. Changing the weekday preserved both span predictions on all 168 editions. Then we moved each clause's authority marker from its prefix to its suffix or vice versa, preserved every word and literal, revised the source version and recomputed the exact character offsets. The move fixed all three previously missed bodies and broke five others. Exact spans across all five weekdays changed from 165/168 to 163/168. Three moved bodies returned a value for a withdrawn field. The five weekdays repeat the same documents. [Reader measurements](results/telephone-views-reader.json) · [Source and span intervention](code/telephone_views_reader.py)

Two classifiers operate on each contextualized sentence at READ publication. One identifies opening, closing or room. The other identifies a current notice, a withdrawal or another rule type. We replaced their predicted labels independently with the fixture labels for one diagnostic query per body. The token-level value extractor kept its learned weights in all conditions.

| Exact opening and closing spans /168 | Learned labels | Supply field | Supply status | Supply both |
|---|---:|---:|---:|---:|
| Original notices | 165 | 168 | 165 | 168 |
| Repositioned notices | 163 | 166 | 165 | 168 |

The original three misses were field-identification errors. Across 504 repositioned sentences the classifier assigned five wrong fields and two wrong statuses. Supplying both labels removed all observed span errors on this panel. This localizes a training target independent of the output voice. [Publication-time interventions](results/telephone-views-binding-audit.json)

We replayed the three withdrawn-field errors through Chromium with the same recognized caller. Each handbook had its own scoped session. In all three the receptionist said “I don't know” for the original notice and again for the empty directory. After moving the notice, it audibly gave a withdrawn opening time on two handbooks, 7:40 a.m. and 4:30 p.m. In the third it still abstained because the opening span was missing even though the closing slot pointed to the wrong field. Across the three sessions, 1,179 frames reached continuous capture with zero missing microphone samples, missed playout slots or compute ticks over 80 ms. These three cases were selected for observed reader errors. They establish the effect on speech and cannot estimate its deployment frequency. [Browser transcripts and source bindings](results/telephone-views-authority-playout.json)

## Reproduce

Use the local speech environment and archived assets from the [telephone listener](telephone-listener.md#reproduce) and [five-edition voice study](schedule-voice.md#reproduce). The control scorer reuses the two verified development state banks in the original run. Traces and generated WAVs stay under the new run directory.

```bash
pkg=experiments.scaling.receptionist.code
run=runs/receptionist-telephone-views-01
python -m "$pkg.telephone_views" "$run"
python -m "$pkg.telephone_views_eval" "$run" field-oracle calls
for arm in repeat-channel varied-channel; do
  python -m "$pkg.telephone_views_fit" "$run" "$arm" || exit 1
  python -m "$pkg.telephone_views_eval" "$run" "$arm" controls || exit 1
  python -m "$pkg.telephone_views_eval" "$run" "$arm" calls || exit 1
done
python -m "$pkg.telephone_views_eval" "$run" varied-channel browser
python -m "$pkg.telephone_views_reader" "$run"
python -m "$pkg.telephone_authority_browser" "$run"
python -m "$pkg.telephone_binding_audit" "$run"
python -m "$pkg.telephone_views_review" "$run"
```
