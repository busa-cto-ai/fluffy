# Reading current and withdrawn notices in either position

A handbook can still print an old time after the office withdraws it. A caller asking for both hours should hear the updated times when both are current and “I don't know” when either is missing. A caller asking only for the surviving field should still get it. In an earlier Chromium replay, moving the authority phrase within its sentence made Fluffy speak withdrawn opening times twice. [Original reader diagnosis and playout](telephone-views.md#where-the-reader-abstained)

## Training comparison

Two continuations start from the same reader. Each trains 4,614 parameters in the sentence field and status classifiers for 8,000 AdamW updates, saving every 500. Every update draws the same 48 new sentence examples twice and rehearses the same 48 older notices and 48 background sentences. The repeat arm presents the original layout twice. The paired arm presents the original and the inverted layout. Both already see prefix and suffix examples across the training set. The comparison isolates seeing the *same notice* in both positions. [Matched trainer](code/placement_fit.py)

The 384 new synthetic English handbooks each have three fields and four editions. Half reuse familiar wording and half use additional training phrases. Values, sentence order and the position of each notice vary. Moving a notice preserves every word and visible number. Source labels and offsets are available to the trainer and scorer. Runtime predictions see the contextual tokens from the actual READ. The local ModernBERT encoder, token pointers, branch listener, retrieval, voice and context limits stay fixed. [Generator](code/placement_data.py) · [Inventories and episode ranges](data/authority-placement.json)

## Evaluation design

The three fresh development panels each contain 64 books. The first recombines familiar field and status expressions in combinations excluded from training. The second uses the earlier held-out wording families with fresh books. The third uses new, evaluation-only field and status phrases. All development values are outside the training partition. A complete book requires exact character spans or correct abstentions for opening, closing and room on all four editions in both layouts. The eight observations share facts within a book. A separate replay reuses the 42 earlier caller handbooks, scoring opening and closing only. [Evaluator](code/placement_eval.py)

Chromium replays one recognized, recorded English hours request, with the office branch supplied. Three sessions recreate the previously observed withdrawal mistakes. A fourth handbook sequence uses newly worded current hours, changes both times, withdraws each time separately while keeping it visible, then removes the directory. The caller recording and candidate 05 voice stay fixed across both readers. English Whisper transcribes actual browser playout. [Browser evaluator](code/placement_browser.py)

## What the readers recovered

A cell reports complete books followed by exact editions across both layouts. Each fresh panel contains 64 books and 512 editions. The earlier caller panel contains 42 books and 336 editions.

| Panel | Starting reader | Repeat original | Paired placement |
|---|---:|---:|---:|
| Familiar expressions in reserved combinations | 59 / 504 | 59 / 504 | 58 / 502 |
| Earlier held-out expression families, fresh books | 1 / 132 | 1 / 204 | 1 / 210 |
| Newly authored expression families, fresh books | 5 / 255 | 11 / 286 | 10 / 286 |
| Earlier caller handbooks | 36 / 328 | 39 / 332 | 39 / 332 |

On the newly authored expressions the paired reader extracted 531/768 current fields exactly and returned a value on 58/768 withdrawn fields. The starting reader scored 493 and 59 respectively. On the earlier held-out wording families, corresponding counts changed from 462 and 304 to 523 and 213. On the familiar expressions the paired reader preserved 749/768 current fields and returned one withdrawn value. Improvement on the earlier caller handbooks also occurred in the repeat control. This single-seed study gives little evidence that explicitly pairing the layouts accounts for the improvement. [Full per-layout and per-field counts](results/authority-placement-written.json) · [Repeat fit](results/authority-placement-fit-repeat.json) · [Paired fit](results/authority-placement-fit-paired.json)

All three readers passed all edits on 9/36 ordinary handbooks and 15/60 opposing-rule handbooks. These retention scores expose existing weaknesses even where the new training preserved the scores.

## Which words matter

For each of the 512 editions per unfamiliar-wording panel, we separately rewrote the authority phrase as “Approved for use” or “Approval withdrawn” and the field as “the opening hour is”, “the closing hour is” or “the room number is”. These diagnostics use the known meaning to produce an equivalent handbook. Every rewrite keeps the values, authority decisions, sentence order and placement. The same frozen paired reader sees each rewritten body. The table counts editions where all three source spans or abstentions are exact.

| Wording shown to the reader | Earlier held-out families /512 | Newly authored families /512 |
|---|---:|---:|
| Original | 210 | 286 |
| Familiar authority phrase | 412 | 446 |
| Familiar field phrase | 230 | 326 |
| Both phrases familiar | 476 | 487 |

On the newly authored wording, replacing just the authority phrase reduced returns for withdrawn fields from 58 to 14 of 768. Replacing just the field phrase reduced them to 15. On the earlier held-out wording those counts were 213, 18 and 154 respectively. Familiarizing both phrases eliminated withdrawn-field returns on these panels, while some current fields still failed. Authority wording is a productive training target. Field identity also matters when only one time remains current. These rewrites use the evaluator's labels, so their gains measure sensitivity to wording and cannot be credited to the deployed reader. [Wording intervention and exact counts](results/authority-placement-wording.json)

## Browser playback

On the three previously identified withdrawal errors, the starting reader spoke withdrawn opening times on two moved editions. The paired reader said “I don't know” on all three. Only two had both underlying spans correct. On the third, the reader put the surviving 09:20 opening time in the closing field and returned no opening time. The missing opening field made a two-field answer abstain. Across the 336 earlier editions, the paired reader also introduced an opposite misassignment on another book, placing its surviving 15:10 closing time in the withdrawn opening field.

On the separate five-edition handbook, **both readers** said 3:10 p.m. and 5:10 p.m., then changed to 9:10 a.m. and 12:50 p.m. on revision. Each spoke “I don't know” on both individual withdrawals and on the empty directory. Both retrieved the correct versions and returned the exact spans throughout that sequence. The four sessions per reader captured 1,830 frames each in aggregate, with continuous microphone capture, zero playout misses and zero compute ticks over 80 ms. The three historical starting-reader traces are reused. [Browser transcripts, binding and timing](results/authority-placement-browser.json)

## Asking for one field exposed an audible error

We replayed two synthetic English office questions, one for each time, on every earlier caller edition where the paired reader put a value in a withdrawn field. The two residual editions above met that criterion. Both readers recognized the requested field, retrieved the right source and revision, and said “I don't know” on every empty-directory control. The table shows the time in actual generated speech on the nonempty books. These are failure-selected cases.

| Handbook facts | Requested | Starting reader said | Paired reader said |
|---|---|---|---|
| Opens 09:20, closing withdrawn | Opening | I don't know | I don't know |
| Opens 09:20, closing withdrawn | Closing | We close at 9:20 a.m. | We close at 9:20 a.m. |
| Opening withdrawn, closes 15:10 | Opening | I don't know | We open at 3:10 p.m. |
| Opening withdrawn, closes 15:10 | Closing | We close at 3:10 p.m. | I don't know |

The second book is a regression. The new reader copied the actual closing time into a spoken opening answer. Keep the reader experimental. The next training comparison should vary withdrawal language and reuse the same clock value in opposite field roles across books. Its spoken evaluation should ask for opening, closing and both on the same editions, crediting both correct source offsets and the audible answer. [Recorded prompts, decisions and transcripts](results/authority-placement-single-field.json)

## Reproduce

Run from the repository root with the receptionist environment and local model assets. The two small fits use CPU. Encoding and playout use the laptop GPU. Browser replay also needs the existing Playwright and Chromium setup.

```bash
pkg=experiments.scaling.receptionist.code
run=runs/receptionist-authority-placement-01
python -m "$pkg.placement_data" "$run"
python -m "$pkg.placement_fit" "$run" repeat
python -m "$pkg.placement_fit" "$run" paired
python -m "$pkg.placement_eval" "$run"
python -m "$pkg.placement_browser" "$run"
python -m "$pkg.placement_wording" "$run"
python -m "$pkg.placement_single" "$run"
```

Local checkpoints are in `$run/{repeat,paired}/`. Per-edition predictions are in `$run/field-decisions.json`, and browser traces and playout are under `$run/browser/`.
