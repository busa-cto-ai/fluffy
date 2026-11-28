# Does a handbook reader follow the clock or the field?

The preceding reader sometimes spoke the surviving closing time when asked for a withdrawn opening time. Asking for both hours concealed this failure because a missing field made the receptionist abstain. This study trains on matched cases in which the same visible time changes its role. It scores opening-only, closing-only and combined requests separately. [Earlier spoken error](authority-placement.md#asking-for-one-field-exposed-an-audible-error)

## Training design

Draw three ordered times, A, B and C. Give one edition opening A and closing B. Give the next opening B and closing C. The middle time changes from closing to opening, and both schedules remain valid daytime hours. Each of the 384 English training handbooks has versions with both hours current, either one withdrawn and both withdrawn. Every edition keeps both times in print. A third field gives the room its own authority notice.

A pair of independently worded handbooks shares the clock triple, room and authority labels. In the **repeat** arms the first book repeats the earlier schedule and its twin repeats the later one. In the **cross** arms each book sees both schedules. Every matched minibatch contains the same numbers with the same field and withdrawal labels. The **narrow** vocabulary has 12 pairs of authority phrases. The **broad** vocabulary adds 24 pairs, including expressions with negation. Field phrases and sentence order are matched across vocabularies. [Data design](data/clock-roles.json) · [English handbook generator](code/clock_roles_data.py)

Four fits start from the previous experimental paired reader. Each uses the same 10,000 AdamW updates, sample draws, retained examples and 500-step checkpoint interval. Only the status and field heads train, a total of 4,614 parameters. ModernBERT, the value pointers, listener, retrieval policy, single output voice and context budgets stay fixed. Values come from split-specific inventories. Deployment schedules enter through READ. [Trainer](code/clock_roles_fit.py)

## Evaluation

- **Fresh written handbooks.** Use 96 separately seeded handbooks (86 distinct clock triples), eight held-out authority pairs and four held-out field-expression families. Each book yields eight editions. Score all three exact spans, including missing fields, individually and jointly. Check the earlier 1,872 source bodies against their saved starting-reader predictions. Measure retention on ordinary, opposing-rule and conflicting-notice handbooks. [Written evaluator](code/clock_roles_eval.py)
- **Three requests against one edition.** The same two synthetic English single-field requests and one recorded human combined request query eight separate fresh handbooks. Each book has eight edits and one empty-directory control, giving 216 calls per reader. Six more calls revisit the two known problem editions. Branch identity is supplied. Whisper small.en transcribes the generated PCM. Score source, revision, intended field, character offsets, spoken values with a.m./p.m. and abstention. The 216 calls reuse three recordings. [Spoken evaluator](code/clock_roles_calls.py)
- **Let speech choose the source.** Eighteen existing synthetic English recordings by two speakers name an office, clinic or library and request opening, closing or room. All three branches are simultaneously available, each with distinct values. Reassign the three complete entries cyclically among the source IDs, withdraw the requested field only at the requested branch, then empty the directory. Score each of 72 turns with the learned branch and field selection. Each recording is replayed across the same underlying corpus. [Multi-branch evaluator](code/clock_roles_branches.py)
- **Browser playout.** For one recorded combined request, switch a single handbook through earlier hours, later hours, two withdrawals and empty. Check the captured waveform, spoken transcripts, underlying spans and 80 ms tick deadlines. This replay supplies the office branch.

## What changed in the reader

The table counts entire editions with all three fields exactly correct, current fields with the right source offsets, and withdrawn fields for which the reader returned any span. An all-null reader would fail every current field.

| Reader | Exact editions /768 | Current fields exact /1,158 | Returned a withdrawn field /1,146 |
|---|---:|---:|---:|
| Starting paired reader | 160 | 645 | 405 |
| Narrow, repeat | 238 | 494 | 87 |
| Narrow, cross | 235 | 487 | 80 |
| Broad, repeat | 235 | 560 | 141 |
| Broad, cross | 238 | 553 | 134 |

All four continuations improved overall edition accuracy while losing some previously correct current fields. Within the matched factorial comparison, both the average wording effect and the average clock-pairing effect on exact editions were 0.0 percentage points. The descriptive 95% intervals from resampling the 96 complete books were respectively −2.41 to +2.34 and −0.65 to +0.59 points. Broader wording returned more withdrawn fields by 4.71 points on average. Crossing roles reduced that error by 0.61 points. These intervals describe one training seed and the sampled books from eight authority families. [Paired effects](results/clock-roles-comparison.json) · [All panels, checkpoints and retention controls](results/clock-roles-written.json)

Broad crossing improved from 286 to 300 exact editions on the preceding unfamiliar-wording set, but fell from 332 to 323 of 336 editions on the earlier caller handbooks. Both the ordinary and opposing-rule controls retained their starting counts of 9/36 and 15/60 fully correct books. With conflicting visible values, broad crossing followed both opposite revisions on 44/60 familiar-combination books and 21/60 unfamiliar-wording books, versus 42 and 20 at the starting checkpoint.

## What reached speech

A passing edition requires all three questions to select the correct source, revision and field, return every requested span correctly, and speak the expected values or abstain. The exact-transcript check agreed with the numeric speech score on every jointly correct fresh turn.

| Eight fresh handbooks, 72 editions including eight empty | Starting reader | Narrow, repeat | Broad, cross |
|---|---:|---:|---:|
| Opening question passed /72 | 51 | 53 | 56 |
| Closing question passed /72 | 40 | 47 | 52 |
| Both-hours question passed /72 | 29 | 34 | 38 |
| All three questions passed on the same edition /72 | 29 | 34 | 38 |
| All nine editions and three questions passed on the same book /8 | 0 | 0 | 0 |
| Spoke any time on an unsupported request /136 | 35 | 0 | 7 |
| Abstained on a supported request /80 | 40 | 58 | 45 |

All three readers selected the requested fields and bound the expected office source and revision on all 216 turns. The broad fit corrected the previously swapped 3:10 p.m. closing answer, but it still said “We close at 9:20 a.m.” on a different book where only opening was authorized. The former gain and the latter failure both survived a separate replay of the two single-field requests. [Starting reader](results/clock-roles-calls-start.json) · [Narrow control](results/clock-roles-calls-narrow-repeat.json) · [Broad crossed fit](results/clock-roles-calls-broad-cross.json)

With branch selection fully learned, the starting and broad readers both retrieved the correct source and revision on all 54 nonempty turns. Redistributing the entries kept all three source identities fixed while changing the facts to be spoken. Both before and after redistribution, complete spoken passes fell from 12/18 at the starting reader to 8/18 with the broad reader. On the targeted withdrawals they rose from 16/18 to 18/18. Both spoke the correct abstention on all 18 empty controls. The 18 recordings name their destination explicitly and share two synthetic input voices and one three-branch catalogue. [Starting unscoped replay](results/clock-roles-branches-start.json) · [Broad unscoped replay](results/clock-roles-branches-broad-cross.json)

In Chromium, both readers initially said 3:10 p.m. and 4:30 p.m. After the source revision, both correctly moved 4:30 p.m. from closing to opening and said the new closing time of 6:05 p.m. The starting reader kept speaking both times after either withdrawal. The broad reader abstained after closing was withdrawn but still spoke 4:30 p.m. after opening was withdrawn. Both abstained with the empty handbook. Each run captured 651 contiguous frames, with zero missing microphone samples, missed playout slots or compute ticks over 80 ms. [Starting browser replay](results/clock-roles-browser-start.json) · [Broad browser replay](results/clock-roles-browser-broad-cross.json)

Whisper's normalized transcript matched the broad reader's actual speech plan on all 216 office turns, including the 42 factual replies. Those turns contained only 16 distinct plans. It also matched all 72 turns in the three-branch replay, which used six distinct plans. This checks utterance intelligibility in a single English voice even when the selected fact was wrong. Naturalness and prosody require separate evidence from the voice experiments. [Plan-to-waveform comparison](results/clock-roles-comparison.json) · [Voice and prosody study](minute-curriculum.md)

## Which decision limits transfer?

At READ publication we supplied the known authority label or the known field identity for each sentence, keeping the other classifier learned. The full passage, pretrained text encoder and learned exact-value pointers were identical. This intervention uses evaluation labels.

| Exact editions /768 | Learned | Supply field | Supply authority | Supply both |
|---|---:|---:|---:|---:|
| Narrow, repeat | 238 | 243 | 734 | 766 |
| Broad, cross | 238 | 242 | 751 | 766 |

“Cancellation of this listing was denied” leaves a notice in force. The broad head labeled all 156 occurrences withdrawn. It also labeled 121/126 occurrences of “The branch reaffirms this notice” withdrawn. These counts repeat phrases across clock swaps and edits. On the paired phrase “Cancellation of this listing was granted” it correctly identified all 148 occurrences as withdrawn. The result identifies a weakness in recognizing authority across formulations, including affirmative language. [Paired interventions and per-phrase confusion counts](results/clock-roles-audit.json)

We then repeated all 216 spoken office calls with the broad reader, supplying only the three sentence authority labels after a nonempty READ. The worker verified the actual passage text. The learned site, field, query, selected address, source and version matched the original traces. Empty directories still performed zero passage encodings. Field identity, character pointers, the speech plan and the acoustic renderer all ran normally. Correct grounded and spoken turns rose from **146/216 to 216/216**, and complete handbooks rose from **0/8 to 8/8**. All 80 supported requests received the correct value and all 136 unsupported requests received the expected abstention. Whisper matched the full intended transcript on every turn. This is a diagnostic ceiling on this panel with three reused recordings. [Spoken authority intervention](results/clock-roles-spoken-status.json)

We also varied which fully contextualized token vectors the **existing** status classifier averaged. It had trained on the complete sentence. On the same 768 editions it scored 238 complete editions with that input, 163 when given only the authority phrase, 108 when given the field and literal, and 96 when given only the last authority word. The diagnostic locates phrase boundaries from the synthetic formatting without supplying their meaning. Replacing the average at inference degraded accuracy. A learned token readout would need training and a matched mean-pooling control. [Frozen-input intervention](results/clock-roles-pooling.json)

## Decision

Keep candidate 05 as the single output voice and the new readers as experimental checkpoints. The next reader comparison should train an authority readout over individual contextual tokens against a matched whole-sentence baseline. Reserve new positive and negative formulations by phrase family. Evaluate both continued access to valid facts and withdrawal of invalid ones, then trace the difference to the spoken answer.

## Reproduce

Use the local receptionist speech environment from the [schedule voice study](schedule-voice.md#reproduce). Run from the repository root. Fit checkpoints and recordings go under the ignored run directory.

```bash
pkg=experiments.scaling.receptionist.code
run=runs/receptionist-clock-roles-01
python -m "$pkg.clock_roles_data" "$run"
for arm in narrow-repeat narrow-cross broad-repeat broad-cross; do
  python -m "$pkg.clock_roles_fit" "$run" "$arm" || exit 1
done
python -m "$pkg.clock_roles_eval" "$run"
python -m "$pkg.clock_roles_audit" "$run"
python -m "$pkg.clock_roles_pooling" "$run"
for arm in start narrow-repeat broad-cross; do
  python -m "$pkg.clock_roles_calls" "$run" "$arm" || exit 1
done
for arm in start broad-cross; do
  python -m "$pkg.clock_roles_branches" "$run" "$arm" || exit 1
  python -m "$pkg.clock_roles_calls" "$run" "$arm" --browser || exit 1
done
python -m "$pkg.clock_roles_review" "$run"
python -m "$pkg.clock_roles_spoken_status" "$run"
```
