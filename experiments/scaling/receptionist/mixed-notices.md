# Can the reader preserve a closing time when an opening rule changes?

The previous reader lost a valid closing time on a browser call after the office updated its opening time. Its learned gate often sent ordinary statements to the classifier for decisions such as approving or refusing a withdrawal. This study compares two training layouts and checks whether either helps on independently published service notices. [Earlier call and gate intervention](decision-factors.md)

## What changed in training

Each of 384 new English handbooks supplies six sentence instances. In one layout an excerpt groups three ordinary notices together and another groups three decision notices. In the mixed layout we swap the target sentence between the excerpts before encoding them with frozen ModernBERT. Both arms see the same six sentences, printed values, current statuses, sentence positions and mini-batch draws. Both also correct the same 54 routing labels for ordinary-corpus sentences that explicitly discuss a decision.

Each run starts from its seed-matched factor reader and updates only the 769 parameters that select the sentence classifier. The optimizer runs for 10,000 updates with checkpoints every 500. Seeds 37 and 83 each have both training layouts. Comparing grouped with mixed isolates layout. Comparing either with its parent also includes extra training and the corrected labels. Candidate 05 renders every answer. [Training and checkpoint export](code/mixed_notices.py)

## What the generated handbooks show

Each cell counts editions with all three fields correct, including abstention for a withdrawn field. The two numbers correspond to seeds 37 and 83. A book contributes several related editions.

| Development passages | Editions | Starting reader | Grouped training | Mixed training |
|---|---:|---:|---:|---:|
| Recombined proposals with two ordinary current neighbors | 384 | 133 / 266 | 313 / 331 | **350 / 349** |
| Unfamiliar decision phrases | 384 | 169 / 105 | 172 / 102 | 165 / 104 |
| Unfamiliar prose | 192 | 61 / 57 | 43 / 51 | 29 / 43 |
| Mixed passages with independently current or withdrawn neighbors | 768 | 286 / 281 | 308 / 299 | 331 / 285 |

On the first panel, the starting gates misclassified 421 and 406 of 768 ordinary neighbors as decisions. Grouped training reduced those counts to 68 and 55. Mixed training reduced both to zero, and both mixed readers extracted 733/768 exact neighbor spans. On the last panel, mixed training beat grouped training at one seed and lost at the other. Unfamiliar prose regressed at both seeds. All four fits classified every one of the 2,304 training sentence instances correctly. [Written comparisons, counts and model hashes](results/mixed-notices-written.json)

Eighteen recorded English questions each asked for one field at a named branch. Each was replayed against five nonempty handbooks and one empty directory per wording panel. On recombined wording, all three training conditions gave 104/108 correct joint outcomes at seed 37 and 103/108 at seed 83. An outcome requires the correct site, field, source, revision, exact span and audible value or abstention. On unfamiliar decision wording the starting, grouped and mixed readers scored 80, 79 and 78 at seed 37, and 68, 71 and 66 at seed 83. The single-field questions ask about the changed rule. Preserving the neighboring fields matters when the caller requests those fields too. [Grouped seed 37](results/decision-factors-calls-grouped-37.json) · [Mixed seed 37](results/decision-factors-calls-mixed-37.json) · [Grouped seed 83](results/decision-factors-calls-grouped-83.json) · [Mixed seed 83](results/decision-factors-calls-mixed-83.json)

In paced Chromium playback, the same recorded human caller requested both hours under six handbook conditions. The office identity was supplied for this replay. The seed-37 starting reader passed 5/6. Both retrained readers passed 6/6, including the previously missed revision. Whisper transcribed the played answer as “We open at 9.10 a.m. We close at 10 a.m.” Both runs captured 780 contiguous frames with zero missing microphone samples, missed playout slots or compute ticks over 80 ms. Grouped training also repaired this call, so the browser result alone cannot attribute the repair specifically to mixing. [Grouped replay](results/decision-factors-browser-grouped-37.json) · [Mixed replay](results/decision-factors-browser-mixed-37.json) · [Recorded playback](../../../runs/receptionist-mixed-notices-01/browser/mixed-37/lexical-grace2/duplex/traces/4697295e0afd4285818c48d3a3d7f008/playout.wav)

## Independent service notices

Eight institutions supply bounded English excerpts covering a change of opening time, a holiday closure and reopening, weekday tables, and prose hours. We selected their text and labeled the clock occurrences before inspecting fitted predictions. Each query asks for one numeric field under the source's stated conditions. Of 32 queries, 25 have a clock, four concern an explicitly closed day, and three lack the requested field. For these last seven, the numeric-answer interface can abstain. An explicit closure could support a more informative reply in a broader interface. [Excerpts, original publishers, locators and occurrence labels](../../../datasets/receptionist-v1/service-notices.json)

The raw view preserves capitalization, punctuation and line breaks between table rows, with HTML spacing normalized. A second view rewrites every clock to 24-hour notation, including distractors and superseded times. Evaluation records exact offsets as well as the value, so a repeated time copied from the wrong day can be detected. A separate diagnostic copies the gold span straight into the speech planner to measure how much clock formatting alone limits the answer. The runtime receives only the passage. [Evaluation and controls](code/mixed_notice_eval.py)

The spoken replay puts each excerpt under the existing library or office directory entry. It uses recorded English questions for that branch, day and field, with the service period supplied by the excerpt. This tests reading external text after learned SEARCH and READ. Discovering the real institution by name and listening to real callers asking about the specific holidays or seasons require different trials. A frozen local Whisper model transcribes Fluffy’s generated waveform. [Caller and speech scoring](code/service_notice_calls.py)

The seed-37 parent and mixed reader produced identical transcripts on all 76 turns, using 12 distinct caller recordings. Both recognized the requested branch, day and field on every turn and selected the expected source and revision on all 64 nonempty turns. Whisper recovered the correct time for 1/25 supported raw questions and 4/25 with normalized clocks. Candidate 05 rendered both readers’ answers. Both produced audible abstention on all 12 empty controls. [Starting reader](results/mixed-notices-public-calls-factors-37.json) · [Mixed reader](results/mixed-notices-public-calls-mixed-37.json)

All six readers copied the correct raw clock on **1/25 supported questions** and produced the correct speech plan on that same question. Even a perfect span selector feeding the current planner would cover only 4/25 raw clocks because it accepts the `HH:MM` spelling. Converting the entire passage to that format raised actual correct extractions to **4/25** and the perfect-selector ceiling to **25/25**. Formatting after the reader had selected its raw span recovered zero additional answers. On two unsupported questions, canonical formatting made an incorrect time speakable. [Counts and formatting controls](results/mixed-notices-written.json)

The reader’s punctuation-based sentence grouping assigned each of the two weekday tables to one group. A follow-up probe tested those same 14 answerable table questions with clock spelling and row selection varied separately. Explicitly delimiting all rows gave 0/14 correct spans in either spelling. Supplying only the requested weekday row gave 0/14 with the original clocks and 3/14 with canonical clocks. Even with the right row isolated, the reader needs to learn which end of a time range answers an opening or closing question. This probe reuses the development tables that exposed the problem. [Row controls](results/mixed-notices-table-layout.json)

On the canonical Dorset excerpt, the caller asked when the library opened on Thursday. The table marks Thursday closed. Fluffy selected the right library and revision but spoke Monday's 2 p.m. opening time. On the raw excerpt it abstained. In the Milton Keynes holiday excerpt, it spoke Tuesday's reopening time as the closing time. These are day and field binding errors with consequences in the generated speech. [Caller traces and transcripts](../../../runs/receptionist-mixed-notices-01/published-calls/mixed-37/turns.json) · [Dorset Council notice](https://www.dorsetcouncil.gov.uk/w/new-library-opening-hours) · [Milton Keynes City Council notice](https://www.milton-keynes.gov.uk/libraries/library-info/library-hours)

## Implications for the next training set

Retain these eight notices as development diagnostics. For the next fit, generate new schedules with randomized weekday values, open–close ranges, closed days, multiple spellings and different row orders. Change one day's hours while keeping an identical time elsewhere, then ask about both days. Train and score the copied source offsets and the normalized value separately. Check whole spoken answers, wrong numeric answers on closed days, and abstention with an empty directory. Reserve independently authored notices from other institutions for confirmation before selecting a checkpoint. None of this requires putting a particular institution's hours into the model weights.

## Reproduction

Run in the local receptionist study environment with the preceding factor readers and candidate 05 assets present. The browser replay also needs the project's Chromium and Playwright setup.

```bash
run=runs/receptionist-mixed-notices-01
pkg=experiments.scaling.receptionist.code
python -m "$pkg.mixed_notices" "$run" prepare
for seed in 37 83; do
  for arm in grouped mixed; do
    python -m "$pkg.mixed_notices" "$run" "$arm" --seed "$seed"
    python -m "$pkg.mixed_notice_replay" "$run" "$arm-$seed" named
  done
done
python -m "$pkg.mixed_notice_eval" "$run"
python -m "$pkg.service_notice_layout" "$run" --device cuda
for arm in factors-37 mixed-37; do
  python -m "$pkg.service_notice_calls" "$run" "$arm"
done
for arm in grouped-37 mixed-37; do
  python -m "$pkg.mixed_notice_replay" "$run" "$arm" browser
done
```
