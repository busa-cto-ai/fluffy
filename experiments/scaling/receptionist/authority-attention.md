# Can a reader tell whether a printed notice still applies?

Accepting a withdrawal retires a notice. Accepting a reinstatement makes it current again. The written time can be identical in all four combinations of decision and outcome. In the preceding study, supplying sentence status labels raised correct grounded and spoken answers from 146/216 to 216/216. This experiment trains the reader to infer those labels from the published handbook. [Earlier intervention](clock-roles.md#which-decision-limits-transfer)

## Reader and training data

The frozen ModernBERT encoder reads the entire passage. At READ publication the control averages contextual token vectors within each sentence. The alternative gives each token a score from one learned 768-dimensional query, applies a softmax over the tokens in that sentence and passes the weighted average to the status classifier. The three possible statuses are current, withdrawn and other. The existing field head and character pointers select the requested source span. This change adds 768 parameters on the text side and runs once per READ. [Reader](code/binding_reader.py) · [Checkpoint loader](code/evidence.py)

Four fits cross pooling method with training wording. For each curriculum, 384 generated English handbooks have four editions apiece. Their values, field assignments, sentence order and status labels match across curricula. The plain condition uses familiar notice pairs. The composed condition uses eight families that combine a decision with an action such as reinstatement or withdrawal. Every fit starts from the same broad clock-role reader and takes 10,000 AdamW updates with the same sample draws and ordinary-sentence rehearsal. Mean pooling trains 2,307 classifier parameters. Learned pooling trains 3,075. [Wording and split seeds](data/authority-attention.json) · [Data generator](code/authority_attention_data.py) · [Trainer](code/authority_attention_fit.py)

## What the evaluations measure

- **Written transfer.** Each reader sees 96 new books combining decisions and actions in six held-out wording families (384 editions). An independent panel has 96 books in four authored prose families (192 editions). Exact edition accuracy requires all three fields and their character offsets, including the absence of any span for a withdrawn field. Earlier written panels measure retention. [Written evaluator](code/authority_attention_eval.py) · [Prose inventory](data/authority-attention-prose.json)
- **Speech.** Four fixed English recordings request opening, closing, room or both hours. Three are synthetic and the combined request comes from a recorded human caller. The starting reader and both composed fits answer each against nine more books per writing style, including empty directories, for 288 turns per reader. The office identity is supplied. Each turn is scored through retrieval, READ revision, exact span and an independent Whisper transcription of the generated waveform. Another 72 turns let the caller select among three branches. [Caller fixtures and scoring](code/authority_attention_calls.py)
- **Mechanism.** Zeroing only the trained query restores uniform token weights while preserving its fitted status classifier. This isolates the inference-time contribution of learned pooling. Comparing two separately trained readouts measures the effect of training with that pooling method. [Intervention](code/authority_attention_intervene.py)

## What transferred to new handbooks?

| Training wording and readout | Training books with all four target statuses correct /384 | New decisions, exact editions /384 | New prose, exact editions /192 | Previous clock-role panel, exact editions /768 |
|---|---:|---:|---:|---:|
| Starting reader | — | 37 | 34 | 238 |
| Plain, mean | 364 | 40 | 34 | 227 |
| Plain, learned weights | 384 | 32 | 45 | 296 |
| Composed, mean | 4 | 44 | 30 | 230 |
| Composed, learned weights | 253 | 46 | 59 | 319 |

On unfamiliar decision wording, all four fits failed to follow the changing *target field* through all four editions of any of the 96 books. With composed training, learned pooling changed whole-edition accuracy by +0.5 percentage points (book-resampled 95% interval −3.6 to +4.7). On the independently authored prose forms the gain was +15.1 points (+8.9 to +21.9). Other tests moved in both directions. On the earlier 512-edition novel-wording panel, learned pooling reduced exact editions from 185 to 128. The intervals resample whole books from these fixed wording families and one training seed. [Per-panel scores](results/authority-attention-written.json) · [Training fit and paired effects](results/authority-attention-comparison.json)

## What callers heard

| Generated answers | Start | Composed, mean | Composed, learned weights |
|---|---:|---:|---:|
| Correct source, span and speech on decision wording /180 | 96 | 95 | 88 |
| Spoke a value on an unsupported decision request /138 | 34 | 37 | 45 |
| Correct source, span and speech on prose /108 | 71 | 66 | 75 |
| Spoke a value on an unsupported prose request /51 | 5 | 4 | 1 |
| Correct spoken abstention on an empty directory /72 (included above) | 72 | 72 | 72 |

On one prose book, learned weighting let the receptionist say “room 276” while it was current and “I don't know” after it was withdrawn. Mean pooling abstained while the room was current and gave room 276 after withdrawal. On a different decision-wording book, learned weighting caused the receptionist to say “We open at 7:40 a.m.” after opening was withdrawn. Mean pooling abstained correctly. Both fits selected the expected source and revision on every nonempty turn. Whisper recovered the speech plan on all 288 turns per reader, including the mistaken ones. Candidate 05 produced every answer. These recordings measure intelligibility for these phrases and provide no new human rating of prosody. [Starting reader](results/authority-attention-calls-start.json) · [Mean pooling](results/authority-attention-calls-composed-mean.json) · [Learned weighting](results/authority-attention-calls-composed-attention.json)

The query itself matters for these decisions. Zeroing it after training reduced exact editions on the previous clock-role panel from 319/768 to 92/768. The learned readout still classified “Cancellation of this listing was denied” as withdrawn on all 156 occurrences. It correctly treated the granted counterpart as withdrawn on 147/148. Flattening the query reversed this bias, correctly handling 152/156 denials and 0/148 grants. Neither setting learned the distinction reliably. [Trained and flattened readouts](results/authority-attention-intervention.json)

On the new decision panel, supplying correct field labels at publication changed the learned-weight reader's exact score from 46/384 to 52/384. Supplying only status labels raised it to 322/384. Supplying both gave 384/384. On prose, the respective scores were 59, 78, 146 and 177 out of 192. Thus status accounts for the largest recoverable gap on both panels. Even with both labels supplied, 15 prose editions still missed a source span. These diagnostic runs use evaluation labels unavailable to the receptionist. [Controlled label replacements](results/authority-attention-intervention.json)

## Spoken retention and branch retrieval

On the eight earlier office books, learned weighting gave correct answers with the correct spans on 157/216 calls, compared with 139 for sentence averages and 146 for the starting reader. It passed all editions of one book. Each of the other readers passed zero. On the separate three-branch directory, all three readers opened the correct source and revision on all 54 nonempty turns. The learned-weight reader spoke the correct answer for 10/18 initial schedules, 12/18 redistributed schedules, 16/18 targeted withdrawals and 18/18 empty directories. Across all four conditions it passed for 4/18 callers, as did the starting reader. [Scoped replay](results/clock-roles-calls-composed-attention.json) · [Mean-pooling branch replay](results/clock-roles-branches-composed-mean.json) · [Learned-weight branch replay](results/clock-roles-branches-composed-attention.json)

In three sequential Chromium runs, the same human question requested both hours across four editions of book 1300005 and an empty directory. All three readers said “I don't know” in all five conditions. Two editions contained both current hours and warranted an answer. The learned-weight reader recovered the exact surviving closing span in one withdrawal condition and abstained correctly. Each run captured 651 contiguous frames with zero missing microphone samples, missed playout slots or compute ticks over 80 ms. [Starting browser replay](results/authority-attention-browser-start.json) · [Mean](results/authority-attention-browser-composed-mean.json) · [Learned weighting](results/authority-attention-browser-composed-attention.json)

## Decision

Keep these readouts experimental and retain candidate 05 as the single English output voice. For the next comparison, supervise the action being considered (withdraw or restore) and the outcome (accepted or refused) separately. Use the same unseen wording families for a matched test against direct status supervision. Require a reader to handle every crossing for the same printed fact, then check its spoken answers and abstentions. A separate blind listening panel remains open for the [voice curriculum](minute-curriculum.md).

## Reproduce

Use the local speech environment and prior assets from the [clock-role study](clock-roles.md#reproduce). The experiment keeps optimizer checkpoints every 500 steps in `runs/receptionist-authority-attention-01/<arm>/last.pt` and exports each reader to `reader.pt` beside it. Run browser trials sequentially on an otherwise idle GPU with the same Chromium setup as the earlier study.

```bash
pkg=experiments.scaling.receptionist.code
run=runs/receptionist-authority-attention-01
python -m "$pkg.authority_attention_data" "$run"
for arm in plain-mean plain-attention composed-mean composed-attention; do
  python -m "$pkg.authority_attention_fit" "$run" "$arm"
done
python -m "$pkg.authority_attention_eval" "$run"
python -m "$pkg.authority_attention_review" "$run"
python -m "$pkg.authority_attention_intervene" "$run"
for arm in start composed-mean composed-attention; do
  python -m "$pkg.authority_attention_calls" "$run" "$arm" transfer
  python -m "$pkg.authority_attention_calls" "$run" "$arm" browser
done
for arm in composed-mean composed-attention; do
  python -m "$pkg.authority_attention_calls" "$run" "$arm" earlier
  python -m "$pkg.authority_attention_calls" "$run" "$arm" branches
done
```
