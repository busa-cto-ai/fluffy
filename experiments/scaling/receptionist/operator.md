# How does an instruction change the spoken answer?

A caller asks when the library opens on Monday. The Monday entry omits its opening time, and the ordinary timetable says 7:40 a.m. With the same caller recording and timetable, Fluffy said “We open at seven forty a.m.” for *always consult* and *never disregard*. It said “I don't know” for *never consult* and *always disregard*. This example comes from a single-voice renderer with learned retrieval and a learned reader. The schedule value comes from the selected READ. [Four WAVs and transcripts](../../../runs/receptionist-operator-01/spoken/factored/field-paired-2-0-0-af_aoede-0.json)

## Training and scoring

Each of 160 English training schedules has four editions plus a control with an unrelated instruction. Within a quartet, only the verb and modifier change. The study assigns each instruction a binary permission to use the ordinary value when the exception omits the requested field. This narrow convention makes the expected answer testable even for double negatives. It covers one kind of handbook rule. Training and evaluation draw their factual values from separate pools. All comparisons use the same frozen ModernBERT, inherited span reader, candidate 05 voice and Mimi codec. [Training vocabulary and budgets](data/operator.json) · [Handbook generator](code/operator_data.py)

At READ publication both new heads locate the instruction sentence and attend to its verb and modifier. The direct head learns permission from the two vectors together. The factored head learns two binary meanings and combines their probabilities. It learns from explicit verb and modifier labels in addition to the sentence and token-location supervision shared with the direct head. The comparison changes the decision structure and its supervision together. Only the new head trains, with 59,333 parameters for direct and 51,207 for factored. Each fit runs 6,000 updates and checkpoints every 500. At inference, the heads receive contextual text vectors and sentence membership. The previous field pointers still choose the governing field and exact value. [Reader](code/operator_reader.py) · [Training and intervention](code/operator_fit.py)

## Written meaning and exact source spans

Each cell reports schedules for which **all four** editions passed, out of 30. The first count requires the right instruction sentence and permission. The second requires the exact factual span or abstention. The first three panels reuse the same schedules across vocabulary conditions.

| Vocabulary | Direct | Factored | Factored with more modifier forms |
| --- | ---: | ---: | ---: |
| Familiar verbs and modifiers | 30 / 22 | 29 / 21 | 30 / 22 |
| Six held-out verbs, familiar modifiers | 9 / 4 | 20 / 13 | 20 / 13 |
| Six held-out verbs and development modifiers | 0 / 0 | 0 / 0 | 20 / 13 |
| Fresh confirmation schedules and wording | 3 / 3 | 10 / 8 | 7 / 3 |

The expanded fit used the same 160 schedules and update budget. It increased the modifier inventory from five to twenty pairs and concentrated token supervision on words distinguishing each pair. The development wording informed this intervention. Even with the correct permission and instruction location supplied, the inherited pointers passed only 22/30 exact-span quartets on the first unfamiliar-verb panel. The confirmation generator sampled three of its four configured modifier pairs and associated each with a particular verb pair. A fully crossed spoken follow-up tests all twelve combinations. [Matched fits and oracle](results/operator-written.json) · [Expanded training design](data/operator-transfer.json) · [Confirmation counts by wording](results/operator-transfer.json)

## Following the answer through to audio

Twenty recorded requests from two synthetic English callers each went through the listener, SEARCH, READ, the reader, candidate 05 and Mimi under twelve handbook conditions. English Whisper independently transcribed each output. A passing trial requires the source and edition, the exact span or null, and the requested spoken number or abstention. A passing quartet requires all four permission reversals on one recording. These offline runs wait for the asynchronous read to finish.

| Reader | Consult/disregard quartets / 20 | Development verb and modifier quartets / 20 | All four controls / 20 |
| --- | ---: | ---: | ---: |
| Previous wording reader | 0 | 0 | 3 |
| Direct | 14 | 0 | 3 |
| Factored | 15 | 0 | 3 |
| Expanded plus ordinary field head | 15 | 9 | 3 |

The combined reader answered 16/20 changed ordinary values and 9/20 explicit overrides correctly, abstained correctly on 11/20 missing values, and abstained on all 20 empty handbooks. The identical recordings allow a paired comparison. They represent a limited range of voices and questions. [Parent](results/operator-spoken-parent.json) · [Direct](results/operator-spoken-direct.json) · [Factored](results/operator-spoken-factored.json) · [Combined](results/operator-spoken-enhanced.json)

For the full crossing, four Monday recordings and four new handbooks each received all three reserved verb pairs with all four reserved modifier pairs. Both readers chose the right source and edition in 192/192 trials. The expanded instruction head alone increased jointly correct spans and audio from 120 to 138/192 and complete quartets from 14 to 22/48. Neither reader passed any of the twelve quartets using “It is compulsory to” and “It is impermissible to.” The 48 quartets reuse four recordings. The result supports a gain on this particular set of instructions and shows exactly where the gain stops. [All twelve pairings, first fit](results/operator-crossed-factored.json) · [Expanded fit](results/operator-crossed-expanded.json)

## Ordinary handbooks and earlier skills

A second head learns separate opening, closing and room spans for a plain weekday schedule. At publication it computes a gate, three token-start scores, three token-end scores and a null option for each field. A learned gate selects whether to use these scores. Training uses 180 independent schedules with two editions, three single-field deletions per edition, plus earlier schedules and passages that should use the existing reader. The 72,202 new parameters trained for 6,000 updates. [Data and held-out layouts](data/ordinary-fields.json) · [Field readout](code/ordinary_fields.py) · [Training recipe](code/ordinary_fields_fit.py)

Across 36 fresh schedules, adding this head raised correct opening **and** closing under both editions from 4 to 14. Only 4/36 schedules passed every field deletion and both complete editions. When both times fell in the same half of the day, the score for both hours fell to 5/36. On 288 older handbooks the combined expanded reader recovered 816/3,455 supported spans and abstained on 356/865 missing facts. Its frozen parent scored 1,667 and 821 respectively. The parent weights are preserved, but a new gate can route familiar passages away from them. [Exact spans, deletions and time-of-day control](results/operator-retention.json)

On those older handbooks the combined reader chose the instruction head for 273 books, the ordinary field head for five, and its parent for ten. Disabling the ordinary head alone recovered 75 missing-fact abstentions and zero supported spans. Disabling both heads reproduced every parent metric, including 39/288 completely correct books versus 10/288 with the heads active. This isolates a routing regression and provides a regression test for future fits. [Routing intervention](results/operator-audit.json)

## Recorded human requests

Thirty-six English telephone callers asked for branch hours. The branch identity was supplied. The existing acoustic listener inferred which fields they wanted and recognized “both times” for eight callers. The first factored reader gave both correct times under both revisions to 0/36. With the expanded instruction head and ordinary field pointers, 6/36 received both times under strict scoring and 7/36 after normalizing Whisper clock spellings. An earlier supervised reader already reached 8/36 on this panel. [First factored reader](results/inheritance-human-operator-factored.json) · [Combined reader](results/inheritance-human-operator-enhanced.json) · [Earlier human benchmark](governing-rules.md)

The combined reader gave an audible abstention on 36/36 empty handbooks and 22/36 incomplete ones. All eight callers recognized as requesting both times received the abstention when one time was deleted. Each of the other fourteen non-abstaining calls had been interpreted as a request for only one field. These outcomes distinguish two requirements for deployment. The reader must withhold unsupported facts, and the listener must recognize the full request. [Matched output and per-field audit](results/operator-audit.json)

## Real-time interruption

Two paced Chromium replays interrupted the opening-time answer during audible playback and asked for closing. The old audio stopped 74 ms and 33 ms after the corrections began. Both sessions selected the expected source and edition and played “We close at five fifty p.m.” Capture was continuous across 429 frames, with zero missed playout slots and zero compute ticks over 80 ms. These are two recorded browser trials. Keep candidate 05 as the live baseline while instruction transfer and earlier handbook accuracy remain uneven. [Browser timing and transcripts](results/operator-enhanced-browser-parent-grace2.json)

## Reproduction

Use the local audio environment, admitted English caller recordings, candidate 05 assets, the previous wording checkpoint and English Whisper. Generated WAVs, optimizer states, exports and per-call traces live in the ignored run directory. The paced browser uses Chromium and Playwright. [Preceding reader study](inheritance.md) · [Dataset inventory](../../../datasets/receptionist-v1/README.md)

```bash
pkg=experiments.scaling.receptionist.code
run=runs/receptionist-operator-01
python -m "$pkg.operator_data" "$run"
for arm in direct factored evaluate; do python -m "$pkg.operator_fit" "$run" "$arm"; done
python -m "$pkg.operator_transfer" "$run"
python -m "$pkg.ordinary_fields_data" "$run"
python -m "$pkg.ordinary_fields_fit" "$run"
python -m "$pkg.operator_review" "$run" combine
for arm in parent direct factored; do python -m "$pkg.operator_audio" "$run" "$arm"; done
for arm in factored expanded; do python -m "$pkg.operator_crossed" "$run" "$arm"; done
for task in retention factored-human enhanced-human enhanced-audio paced; do
  python -m "$pkg.operator_review" "$run" "$task"
done
python -m "$pkg.operator_audit" "$run"
python -m unittest "$pkg.test_operator"
```
