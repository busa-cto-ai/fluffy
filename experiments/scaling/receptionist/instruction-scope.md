# Which handbook instruction applies?

One recorded Monday caller asked when the library opens. With an applicable fallback instruction the contextual reader said “We open at seven a.m.” Swapping which instruction was current elicited “I don't know.” Changing only the ordinary value produced “We open at seven forty a.m.” With both instructions retired, it incorrectly repeated seven. All four queries used the same caller PCM. [Trial, exact spans and Whisper transcripts](../../../runs/receptionist-instruction-scope-01/spoken/context/field-paired-2-0-0-af_aoede-0.json) · [Previous instruction study](operator.md)

## Locating the operative rule

Each training handbook contains two opposite instructions. Editions swap their status or audience while preserving the words, facts and positions. Two further editions contain only inapplicable instructions. One supplies the requested field explicitly. It repeats a withdrawn value so that a correct number copied from the wrong occurrence fails. The 192 training and 60 confirmation schedules use different status phrases and factual values. The model receives the ordinary handbook text at READ publication. Only training sees the applicable sentence index. [Generator and reserved language](data/instruction-scope.json)

Three fits use identical batches for 6,000 updates, with an optimizer checkpoint every 500. All include older handbooks, plain weekday schedules, earlier explicit policies, and the new paired editions. The threshold fit updates only the old null-decision bias. The locator fit updates the 65 coefficients scoring the existing 64-wide features. The contextual locator learns 769 coefficients scoring mean ModernBERT token vectors directly for each sentence, with a null option. The frozen verb and modifier heads then read the selected sentence. The locator trains on sentence indices. Fluffy copies the answer value from the selected passage span at inference. The voice, retrieval weights and context lengths are fixed. [Trainer](code/scope_fit.py) · [Serving path](code/scope_reader.py)

| Reader | Both scope decisions / 60 | Both exact answers / 60 | Earlier books sent to instruction head / 288 | Earlier exact spans / 3,455 | Earlier correct abstentions / 865 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous combined reader | 9 | 7 | 273 | 816 | 356 |
| Refitted threshold | 8 | 6 | 273 | 816 | 356 |
| Threshold at minimum balanced training loss | 5 | 6 | 205 | 1,118 | 432 |
| Refitted 64-wide locator | 6 | 5 | 11 | 1,662 | 714 |
| Contextual locator | 49 | 37 | 0 | 1,667 | 746 |

The optimized threshold was solved directly on training features. Changing the intercept preserves the ranking of the two sentences. The contextual locator recovered its frozen parent's 1,667 earlier exact spans. Five earlier handbooks still went through the ordinary field head, which answered from entirely superseded schedules. The parent had abstained correctly on all 75 requests from those five books. [Written results and controls](results/instruction-scope-written.json) · [Earlier routing intervention](results/operator-audit.json)

## From routing to speech

On 20 recorded English library requests from two synthetic voices, the previous reader answered both opposing editions correctly on 3/20 recordings. The refitted locator scored 0/20 and the contextual locator scored 11/20. A pass requires the authorized source, revision and exact span or null, plus the expected number or abstention in Whisper's transcription of the generated audio. All three abstained on 20/20 empty corpora. The contextual locator retained the previous 15/20 consult/disregard and 9/20 broader-wording scores. With branch identity supplied, it gave both times under two editions to 7/36 recorded human telephone callers after clock normalization, or 6/36 strictly. Only eight requests were recognized as asking for both fields. [Previous reader](results/instruction-scope-spoken-original.json) · [Refitted locator](results/instruction-scope-spoken-locator.json) · [Contextual reader](results/instruction-scope-spoken-context.json) · [Single-instruction controls](results/operator-spoken-scope-context.json) · [Human callers](results/inheritance-human-scope-context.json)

## What happens when a field has been retired?

A separate panel keeps the opening, closing and room values in the document while changing which are current. Each of 144 training and 60 confirmation schedules has four editions. All fields are current, all are retired, only the requested field is current, or only the other two are current. Values, status wording and field wording are reserved by split. [Corpus design](data/field-authority.json)

A 3,076-parameter linear head learns three field-availability scores and one score for an excluded policy sentence. The field scores can force abstention. When all detected policy text is excluded, the optional policy branch applies strict replacement to missing exception fields. On wholly retired confirmation handbooks, the two checks together raised correct abstentions from 143 to 170/180. On books with only the requested field current they reduced correct values from 9 to 0/60. The human two-edition score fell from 7 to 0/36. Each check was also evaluated separately on the same weights. [Written ablations](results/instruction-scope-support.json) · [Human caller outcomes](results/inheritance-human-scope-support.json)

Supplying the correct sentence while keeping the token pointers frozen raised the contextual reader from 9 to 59/60 on those sole-current values. Two further fits started from the contextual reader and updated its existing 72,202-parameter ordinary field head. Both saw the same handbook draws, earlier span supervision and passage-admission targets. The second also learned the exact start, end and null for each field on the status-tagged books. At step 6,000, the admission-only control copied 51/60 sole-current values and abstained on 25/180 wholly retired fields. Additional span supervision gave 47/60 and 37/180 respectively. Neither fit handled all four edits of the requested field on any of the 60 reserved schedules. [Matched fits](code/authority_span_fit.py) · [Source-sentence intervention and held-out spans](results/field-authority-spans.json)

Thirty recorded English library questions cover five weekdays, two voices and three fields. All four readers selected the correct source and revision in all 120 trials per reader. Counts below require both the correct source span or null and the audible answer.

| Reader | All current / 30 | All retired / 30 | Only requested field current / 30 | Only requested field retired / 30 | All four edits / 30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Contextual locator | 5 | 24 | 10 | 21 | 0 |
| Field filter | 3 | 30 | 0 | 29 | 0 |
| Admission training | 29 | 5 | 27 | 3 | 0 |
| Admission and span training | 25 | 5 | 25 | 8 | 0 |

The all-current and all-retired columns expose opposite errors. An always-abstaining system would pass the retired column. A system copying every visible value would often pass the current column. On the older human panel, span training restored both correct times across both editions for 8/36 callers after clock normalization, 7/36 strictly. This matches the previous best on these callers. It abstained on 36/36 empty handbooks and 20/36 incomplete ones. [Contextual locator](results/field-authority-spoken-context.json) · [Filter](results/field-authority-spoken-support.json) · [Admission](results/field-authority-spoken-admission.json) · [Span training](results/field-authority-spoken-copy.json) · [Human calls](results/inheritance-human-scope-copy.json)

On the 60 written schedules we then changed only the wording, keeping numbers, sentence order, labels and weights fixed. The span-trained reader passed all four edits for 0/60 requested fields with reserved wording, 3/60 with familiar status phrases alone, 0/60 with familiar field phrases alone, and 32/60 with both familiar. Nineteen of those 60 schedules passed every field in every edition. This identifies the combination of status and field phrasing as a transfer problem even when the retrieved document is correct. [Paired wording intervention](results/field-authority-wording.json)

## Four handbook revisions during browser playback

Two recorded English callers each repeated the same Wednesday opening question four times on the browser clock. The correct spoken sequence was ten a.m., abstain, ten a.m., abstain. The fourth edition kept the closing time and room current while retiring only the opening time. This Wednesday schedule was fixed before scoring. Each row below used the same source, facts, caller audio and revision order.

| Reader and handbook wording | Spoken answers for each caller, in revision order | Correct turns | Complete calls |
| --- | --- | ---: | ---: |
| Contextual locator, held-out wording | Abstain · abstain · abstain · abstain | 4/8 | 0/2 |
| Span-trained reader, held-out wording | Ten · ten · ten · ten | 4/8 | 0/2 |
| Same span-trained reader, familiar wording | Ten · abstain · ten · ten | 6/8 | 0/2 |

On familiar wording the reader correctly withheld the time when the whole schedule was retired. It still announced ten when only the opening time had been withdrawn. Across all six sessions, the runtime retrieved the correct revision on all 24 turns. Capture was continuous across 3,255 audio frames, with zero missed playout slots and zero compute steps over 80 ms. The persistent error concerned which field the withdrawal applied to. [Contextual reader](results/field-authority-browser-context.json) · [Span-trained reader](results/field-authority-browser-copy.json) · [Familiar wording](results/field-authority-browser-copy-familiar.json) · [Listen to all four familiar-wording replies](../../../runs/receptionist-instruction-scope-01/status-browser/copy-familiar/parent-grace2/duplex/traces/67f18a397ba544e6867328507bfb765a/playout.wav)

## Utterance and prosody

Across the four offline panels, 530 pairs shared the same planned words when comparing the respective baseline to the span-trained reader. All 530 generated identical PCM after trimming digital silence at the ends. For the span-trained reader, 20 distinct correctly grounded factual replies had an exact sentence match in the admitted American-English reference set. Whisper transcribed all 20 correctly after clock normalization. Their median spoken duration was 1.17 times the reference. Median pitch-contour correlation was 0.29, measured on 50 normalized time points per utterance. These lines verify pronunciation of those answers and leave room to improve pacing and intonation. The latest blind voice comparison still favors candidate 05. [Waveform hashes, per-line prosody and transcripts](results/instruction-scope-audit.json) · [Listening record](results/voice-review-05.json)

## Reproduction

Run from the repository root with the local audio environment and the preceding study's checkpoint and training banks. All six fits save optimizer state every 500 updates. The reader exports, per-call source traces and generated WAVs live under the ignored run directory. Chromium with Playwright is required only for the paced runs.

```bash
pkg=experiments.scaling.receptionist.code
run=runs/receptionist-instruction-scope-01
python -m "$pkg.instruction_scope" "$run"
python -m "$pkg.scope_fit" "$run" --device cuda
python -m "$pkg.scope_evaluation" "$run"
for arm in original locator context; do python -m "$pkg.scope_audio" "$run" "$arm"; done
python -m "$pkg.field_authority" "$run"
python -m "$pkg.scope_support_fit" "$run"
python -m "$pkg.authority_span_fit" "$run"
python -m "$pkg.field_wording" "$run"
for task in written spans spoken spoken-copy; do python -m "$pkg.scope_support_review" "$run" "$task"; done
for arm in context support admission copy; do python -m "$pkg.authority_replay" "$run" "$arm"; done
for arm in context support copy; do
  for panel in single human; do python -m "$pkg.scope_controls" "$run" "$arm" "$panel"; done
done
for arm in context copy copy-familiar; do python -m "$pkg.scope_support_review" "$run" "browser-$arm"; done
python -m "$pkg.scope_audit" "$run"
python -m unittest "$pkg.test_instruction_scope"
```
