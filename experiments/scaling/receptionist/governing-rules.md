# Selecting the governing rule before answering

A handbook can override its weekday default without supplying a replacement closing time. In our earlier spoken test, the reader fell back to the superseded value on 12/20 deleted-field calls. The experimental reader first chooses which rule governs the requested day. It then looks for the requested field among the sentences attached to that rule. [Observed failure](default-rules.md) · [Study design](data/governing-rules.json)

## Architecture and training

The frozen ModernBERT encoder reads the complete passage as before. At publication, a 110,313-parameter head uses the first and mean token representations of each sentence for three predictions.

- **Governing heading.** Each of five weekday queries chooses a sentence or null. The choice is shared across opening, closing and room requests.
- **Sentence membership.** Each sentence chooses a heading or null through learned attention with a relative-distance bias. A field may appear several sentences after its heading.
- **Field presence.** Each sentence predicts which fields it states. If the selected rule contains the requested field, the frozen token pointers extract its value. Otherwise the reader can abstain.

The head compiles the decisions for the 15 day/field combinations at publication. The runtime can mix their sentence distributions for soft acoustic queries. The existing per-token read bank, passage limit, speech context, codec, retriever and output voice are fixed. Gold headings, membership, and field annotations are used only in training and diagnostics. [Reader](code/governing_reader.py) · [Runtime loading](code/evidence.py)

The first two fits used the same 120 schedules, each in two layouts and five edits, with identical initialization and 6,000 updates. Both optimized final answer-sentence or null prediction through a differentiable approximation. One also received explicit labels for the three intermediate decisions. Both used the same hard rule selection at inference. Forty held-out schedules used different wording and held-out values. The 6,000 queries share those 40 schedules. [Generator](code/governing_data.py) · [Trainer](code/governing_fit.py)

## Wording intervention

The supervised model selected the correct answer sentence or null for all 18,000 training queries. With the development wording, it assigned 1,479/2,000 weekdays to the correct heading. We rewrote headings and field phrases separately on the exact same development schedules, preserving values, labels, order and sentence boundaries.

| Wording changed to familiar forms | Correct heading | Supported exact span | Correct missing-field abstention |
| --- | ---: | ---: | ---: |
| Neither | 1,479/2,000 | 2,989/5,244 | 444/756 |
| Headings only | 1,934/2,000 | 4,294/5,244 | 606/756 |
| Field phrases only | 1,578/2,000 | 3,511/5,244 | 538/756 |
| Both | 1,955/2,000 | 4,879/5,244 | 663/756 |

Changing just the wording recovered many supported answers. This diagnostic uses evaluation information. We then trained a fresh reader to the same 6,000 updates and matched each draw of an underlying training schedule. For each draw we sampled the original phrasing or one of two English rewrites. We reserved a third vocabulary and 32 further schedules for a separate transfer test. [Wording intervention](results/governing-rule-wording.json) · [Training vocabulary and held-out phrases](data/governing-language.json)

| Reader | Development exact span / 5,244 | Development abstention / 756 | New vocabulary exact span / 4,134 | New vocabulary abstention / 666 | Earlier handbooks exact span / 3,455 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Candidate 05 | 2,451 | 453 | — | — | 1,774 |
| Previous default-rule reader | 2,708 | 544 | 1,988 | 284 | 1,679 |
| New head, answer supervision alone | 2,428 | 52 | — | — | 469 |
| New head with rule labels | 2,989 | 444 | 1,101 | 547 | 525 |
| Rule labels and wording variation | 3,281 | 507 | 2,309 | 450 | 606 |

Wording variation more than doubled correct supported spans on the new vocabulary. Correct abstentions fell by 97 on the same panel. All three new fits lost substantial accuracy on the earlier handbooks, even though their exports retained all 19 candidate 05 reader tensors bit-for-bit. Candidate 05 remains the deployed reader. [Matched fits and retention](results/governing-rule-training.json) · [New vocabulary and transfer](results/governing-rule-language.json)

## Spoken evaluation

Twenty recorded weekday questions from two synthetic English voices ran through the ordinary acoustic service, weekday and field readouts. Each saw five edits in two layouts, with the same facts, caller PCM and source identity. Paragraphs move each field into a sentence after the heading. Changed text has its own revision. A further intervention changes only the replacement instruction to explicitly permit inheritance of omitted details. The other panel uses the 36 recorded human branch-hours requests and their 36 fresh versioned catalogues, with the branch identity supplied. Each replay uses the asynchronous lookup, reader and candidate 05 voice. Whisper independently transcribes the emitted PCM. Functional replays wait for the worker. [English human audio and attribution](../../../datasets/receptionist-v1/README.md#human-requests-for-branch-hours) · [Cases and scoring](code/governing_audio.py)

For one recorded branch-hours request, the supervised reader extracted and spoke 7:00 a.m. and 5:10 p.m. Changing the handbook yielded 10:00 a.m. and 5:50 p.m. Removing one time or emptying the handbook produced “I don't know.” The acoustic listener classified eight of the 36 callers as requesting both times. On the remaining 28 it requested opening alone (12), closing alone (12), or a room (4). [Caller recording](../../../work/receptionist/human-fields/clips/1258ddf80f084499.wav) · [First answer](../../../runs/receptionist-governing-rules-01/spoken/supervised/human/1258ddf80f084499-human-original.wav) · [Revised answer](../../../runs/receptionist-governing-rules-01/spoken/supervised/human/1258ddf80f084499-human-revised.wav) · [Transcript and span trace](../../../runs/receptionist-governing-rules-01/spoken/supervised/human/1258ddf80f084499.json)

| Reader | Both times and both source spans in both editions, strict ASR / 36 | With clock spelling normalized / 36 | Missing one time, abstained / 36 | Empty handbook, abstained / 36 |
| --- | ---: | ---: | ---: | ---: |
| Previous default-rule reader | 0 | 0 | 32 | 36 |
| Answer supervision alone | 1 | 1 | 36 | 36 |
| With rule labels | 7 | 8 | 23 | 36 |
| With rule labels and wording variation | 7 | 8 | 25 | 36 |

The post-hoc audit recognizes Whisper's “6 o 5 p.m.” as 6:05 p.m. It changed one trial for each supervised reader, on the same output waveform. We verified all 1,456 WAV hashes and matched caller input, gold handbook, retrieved source and acoustic field across readers. Each reader saw the same 56 recordings repeated under edits. [Scoring audit and original transcripts](results/governing-rule-clock-words.json)

On the 20 synthetic calls, changing only the written instruction distinguishes two capabilities. A full replacement requires abstaining when the exception omits the requested detail. A partial replacement explicitly authorizes the ordinary weekday value. Each column below counts calls with the expected words in the generated audio. The two instruction columns use the inline layout and identical caller PCM. The last column requires the correct response to both instructions for the same recording.

| Reader | Paragraph exception / 20 | Paragraph missing detail / 20 | Full replacement, abstain / 20 | Partial replacement, speak value / 20 | Both instructions / 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous default-rule reader | 10 | 8 | 8 | 14 | 2 |
| Answer supervision alone | 2 | 10 | 6 | 2 | 0 |
| With rule labels | 18 | 20 | 8 | 4 | 0 |
| With rule labels and wording variation | 18 | 18 | 6 | 10 | 0 |

All three new fits trained on full replacement. Their single-heading decision applies the selected day to every requested field. A handbook that explicitly inherits an omitted field requires access to a second heading for that field. Future training should pair the two instructions over identical facts and score both spoken responses together. [Previous reader](results/governing-rule-spoken-previous.json) · [Answer supervision](results/governing-rule-spoken-latent.json) · [Rule supervision](results/governing-rule-spoken-supervised.json) · [Wording variation](results/governing-rule-spoken-augmented.json)

## Paced browser interruption

Chromium replayed the same two English caller voices through the live localhost service. Each asked for Monday's opening time and interrupted the first reply to request closing. The handbook specified 3:10 p.m. and 5:50 p.m. All six replays captured the incoming samples continuously, detected audible overlap, chose the correct source and edition on both turns, and recorded zero playout misses. The last audible sample from the first reply occurred 23–94 ms after correction onset. One candidate 05 compute tick exceeded 80 ms across the 1,287 ticks in the study.

Candidate 05 planned the correct opening time and spoke the correct closing time for both voices. The supervised reader planned 10:00 a.m. on both first turns, then spoke the correct closing time. The reader trained with wording variation said “I don't know” on both turns for both voices. The interruption cut off the opening replies, so the first-turn time is scored from the plan. Whisper scored the completed closing reply from browser playout. These two scripted interruptions per reader measure this laptop and catalogue. [Candidate 05](results/governing-rule-parent-browser-parent-grace2.json) · [Supervised](results/governing-rule-supervised-browser-parent-grace2.json) · [With wording variation](results/governing-rule-augmented-browser-parent-grace2.json)

## Reproduction

Start with the existing candidate 05 bundle, default-rule comparison reader, trained hours listener, admitted caller media, local Whisper-small.en and reader retention banks. From the repository root, use the local audio environment. The paced test also needs Chromium and Playwright available to Node.

```bash
pkg=experiments.scaling.receptionist.code
run=runs/receptionist-governing-rules-01
python -m "$pkg.governing_data" "$run"
python -m "$pkg.governing_fit" "$run"
python -m "$pkg.governing_wording" "$run" --device cpu
for arm in previous latent supervised; do
  python -m "$pkg.governing_audio" "$run" --arm "$arm"
done
python -m "$pkg.governing_language" "$run"
python -m "$pkg.governing_compare" "$run"
python -m "$pkg.governing_clock_words" "$run"
python -m "$pkg.governing_duplex" "$run"
```

Weights, optimizer checkpoints, generated WAVs and per-caller traces stay in the run directory. Both trainers checkpoint every 500 updates.
