# Reading a weekday default

A human caller asked for local branch hours. The receptionist found the current handbook but abstained when the times appeared in one default rule. With the same times listed for each weekday, it could speak both. This study holds the listener, retriever, ModernBERT encoder, token pointers and candidate 05 voice fixed. It changes how the reader chooses a supporting sentence or abstains. [Original audio study](human-hours.md) · [Study design](data/default-rules.json)

## Matched training

The original edition-status classifier admitted the relevant sentence in both handbook revisions. Even with the status filter bypassed, the sentence decision chose null for opening and closing. We retrained the existing sentence-query and sentence-key projections and the learned null vector, totaling 17,792 parameters. Inference uses the original architecture and cache sizes. [Trainer](code/default_rule_fit.py)

Both fits used 6,000 optimizer updates, batches of 24 handbooks and checkpoints every 500 updates. The control used the earlier ordinary and archived handbook curriculum. The mixed fit replaced half of each batch with examples from 192 new synthetic schedules. Every schedule appeared in two editions and two equivalent layouts. Training included missing fields, archived facts, and exceptions that can omit a field even when the default supplies it. The two editions use disjoint values. Development used 64 independent schedules with different wording and held-out values. No telephone audio or deployment handbooks entered either fit. [Handbook and span generator](code/default_rules.py)

## What changed in the reader

The table counts exact character spans for facts and null selections for missing details. Each layout contains 128 documents from 64 schedules. The 15 queries per document cover five weekdays and three fields.

| Development measure | Candidate 05 | More rehearsal | Mixed curriculum |
| --- | ---: | ---: | ---: |
| Default rule, supported spans | 488/1,424 | 481/1,424 | 894/1,424 |
| Default rule, missing details | 488/496 | 492/496 | 484/496 |
| Explicit weekdays, supported spans | 1,409/1,424 | 1,371/1,424 | 1,370/1,424 |
| Explicit weekdays, missing details | 314/496 | 432/496 | 464/496 |
| Every query correct in both layouts and editions | 8/64 | 8/64 | 13/64 |

With the correct sentence supplied, the frozen token pointers could recover **every supported default-rule span**. Of the 530 remaining misses for the mixed reader, 519 were abstentions and 11 selected another sentence. The hardest field was closing time, with 152/474 exact default-rule spans, up from 30/474. Older ordinary handbooks dropped from 629/640 to 610/640 supported spans. On older revision handbooks, the same score fell from 771/2,394 to 679/2,394. These regressions matter for a general receptionist. [All slices and checkpoint fingerprints](results/default-rule-training.json) · [Error attribution](results/default-rule-errors.json)

## Would lowering the abstention threshold suffice?

We left the original reader weights intact and calibrated either one null-score offset or one per field on 48 separate schedules in two editions. Selection required at least the mixed reader's calibration count of correct missing-field abstentions. On unseen default-rule wording, the per-field offsets extracted **1,027/1,424** supported spans, exceeding the mixed reader's **894/1,424**. They also selected unsupported text on **78/496** missing requests, compared with **12/496** for the mixed reader. The offset control shows why supported-answer accuracy and willingness to abstain need separate reporting. [Threshold selection and transfer](results/default-null-control.json)

## Human callers asking for both times

Each of the 36 English telephone recordings received its own fresh office handbook. Three readers heard the identical PCM under both editions, a single-field deletion and an empty directory. The branch identity was supplied in every arm. The listener recognized the complete-schedule request on eight calls. **No reader delivered both times on any fresh answerable call.** Across those eight recognized requests and two editions, the mixed reader returned null for closing time on all 16, even though it extracted opening time on 15. All 36 empty-directory calls elicited an audible abstention in each arm. With a single time deleted, the mixed reader abstained on 32/36. [Direct PCM, source and spoken-value comparison](results/default-rule-spoken.json)

On the earlier shared handbook, the mixed reader delivered both times on 8/36 recordings under the original edition and only 1/36 under the revision. The different outcome on 36 new handbooks shows why repeated recordings with a single fact pair can overstate transfer. These listeners and handbooks are development panels.

## Does a spoken answer follow the exception?

Twenty held-out English recordings from two synthetic callers asked for office opening or closing times across five weekdays. Each recording was replayed against five edits of the same catalogue, through the ordinary acoustic service and weekday heads, SEARCH, READ, and single-voice output. The reader was the only checkpoint changed. Both systems obtained the intended source and version on every nonempty call. Whisper scored the generated audio. These functional replays wait for the actual tool worker.

| Handbook change | Candidate 05 correct spoken replies | Mixed reader |
| --- | ---: | ---: |
| Default rule only | 2/20 | 10/20 |
| Add an exception for the requested day | 14/20 | 20/20 |
| Move the exception to another day | 6/20 | 12/20 |
| Delete the requested field from the applicable exception | 14/20 | 8/20 |
| Empty directory | 20/20 | 20/20 |

The handbook says a listed day replaces the full weekday rule. On all twelve failed deletion calls, the mixed reader spoke the superseded default value. On one Monday recording it correctly changed opening time from 10:55 a.m. to 7 a.m. upon adding the exception, then incorrectly returned to 10:55 a.m. when only the exception's opening field was removed. Neither reader got all five conditions correct for a single caller recording when scoring both the trace and audio. [Spoken scorecard](results/default-rule-exceptions.json) · [Monday default](../../../runs/receptionist-default-rules-01/exceptions/mixed/field-paired-0-0-0-af_aoede-0-default.wav) · [Monday exception](../../../runs/receptionist-default-rules-01/exceptions/mixed/field-paired-0-0-0-af_aoede-0-exception.wav) · [Missing field](../../../runs/receptionist-default-rules-01/exceptions/mixed/field-paired-0-0-0-af_aoede-0-deleted.wav)

On all twelve erroneous deletion replies, the other two field queries independently selected the correct weekday sentence. The requested field alone selected the weekday default. In this one-row-per-rule dataset a disagreement check would have flagged all twelve and none of the 42 correct supported replies. This is a diagnostic on observed traces. A handbook can legitimately put its opening time, closing time and room in separate sentences. The next applicability experiment needs both layouts and should score wrong factual answers separately from abstentions. [Cross-field decision audit](results/default-rule-agreement.json)

## Reproduction

Use the local audio environment, the candidate 05 bundle, the previously fitted hours listener, the reviewed human caller panel and the reader rehearsal banks. The GPU commands run on the laptop. Writes under `runs/` are ignored by Git.

```bash
pkg=experiments.scaling.receptionist.code
run=runs/receptionist-default-rules-01
python -m "$pkg.default_rules" "$run"
python -m "$pkg.default_rule_fit" "$run"
python -m "$pkg.default_rule_errors" "$run"
python -m "$pkg.default_null_control" "$run"
python -m "$pkg.default_rule_audio" "$run"
python -m "$pkg.default_rule_exceptions" "$run"
python -m "$pkg.default_rule_agreement" "$run"
```
