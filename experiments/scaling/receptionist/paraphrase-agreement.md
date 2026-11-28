# Reading the same handbook rule in different words

A receptionist should give the same answer when a handbook rephrases a rule and change its answer when another edition becomes applicable. We crossed these two interventions within each handbook. The written reader received the correct weekday and field. The speech system had to infer both from the recording, retrieve the source, read its text and say the answer. Whisper small.en transcribed the generated waveforms. All fits shared the English listener, retrieval, candidate 05 voice and existing context limits. [Training and assessment protocol](data/paraphrase-agreement.json) · [Caller replay](code/paraphrase_audio.py)

## Does requiring agreement improve the reader?

Two wordings and two assignments of applicable edition produced four versions of each of 384 training books. Each minibatch included all four versions of each sampled book, plus ordinary and archive rehearsal. The supervised control learned the correct sentence under each condition. The second objective also encouraged the two wordings to assign similar probabilities to corresponding sentences for each supported request. Edition swaps remained separate. Each arm updated the same 85,393 parameters for 6,000 steps at each of two seeds. We assessed the final checkpoints. [Trainer](code/paraphrase_fit.py)

The 128 development books used eight reserved description pairs and development-only factual values. An exact written answer required the correct character span on all four versions. A correct spoken answer required exact normalized transcripts of all four replies to the same recording.

| Endpoint | Exact supported spans /1,531 | Correct spoken facts /24 | Missing-field abstentions /8 | Empty-corpus abstentions /32 |
| --- | ---: | ---: | ---: | ---: |
| Starting fact ranker | 406 | 5 | 8 | 32 |
| Supervised, seed 7643 | 455 | 10 | 8 | 32 |
| Supervised, seed 18401 | 460 | 10 | 8 | 32 |
| With agreement, seed 7643 | 340 | 8 | 8 | 32 |
| With agreement, seed 18401 | 341 | 8 | 8 | 32 |

Adding agreement cost 7.5 and 7.8 percentage points of exact written accuracy compared with the matched supervised fits. Paired intervals from resampling whole books within their first wording family were −9.7 to −5.4 and −9.9 to −5.7 points. These intervals cover these fixed wording families. Both supervised fits improved over their starting checkpoint. That comparison includes the effect of further training as well as exposure to paired wording.

All five readers opened the correct source and revision on the 128 populated calls per reader. On written requests the frozen support decision returned null on 1,597 of 6,124 individually answerable variants. A ranking change alone cannot recover these. On missing written requests all readers gave the correct null on all four versions for 316/389 requests. The system can also abstain when the selected text cannot be rendered as the requested field. [Paired results, uncertainty intervals and waveform trace hashes](results/paraphrase-agreement.json)

## Can the text embeddings distinguish the applicable edition?

An exploratory readout averages frozen ModernBERT token vectors within a sentence. It fits 768 linear weights using the difference between that physical sentence's representations before and after an edition swap. The weekday, value and position stay fixed in each comparison. At inference one READ supplies the sentence scores. The reader adds them to its written ranks while preserving its prior decision about whether it can answer. [Readout and scoring](code/edition_margin.py) · [Selection protocol](data/edition-margin.json)

On calibration, scale 1 raised exact supported answers across all four versions from 363 to 425 and retained the starting reader's ordinary and archive counts. On development, the readout scored the applicable version higher in 1,869 of 2,048 sentence comparisons. Exact supported answers rose from 406 to 438 on the written panel and from 5 to 6 on the 24 spoken questions. This separates sensitivity to edition language from selecting the correct weekday and field and getting the words to the caller. [Calibration, exact spans and spoken answers](results/edition-margin.json)

## When just one rule changes

We froze three endpoints and held out a further 24 recordings from the same English development caller. Their waveform hashes were disjoint from the first 32. Six new English description pairs marked handbooks in which both editions supplied applicable rules. One rule changed in the second revision. Each recording was replayed against both wordings of both revisions, then against an empty catalog. The panel required a changed answer on 12 questions, preservation of an existing answer on six, and abstention for six missing fields. [Independent sampling recipe](data/local-rule-revision.json)

| Fully correct spoken result | Starting reader | Supervised, seed 7643 | Direct edition readout |
| --- | ---: | ---: | ---: |
| Changed fact, all four versions /12 | 2 | 3 | 2 |
| Unaffected fact, all four versions /6 | 1 | 1 | 1 |
| Missing field, all four versions /6 | 6 | 6 | 6 |
| Empty handbook /24 | 24 | 24 | 24 |

On the Tuesday library-room question, the supervised reader said room 376 before the revision and room 387 afterward under both wordings. The starting reader reversed those answers under the second wording. Across the 72 individual supported calls, the supervised endpoint gave 35 exact spoken answers. On the 37 misses its inferred request and retrieved version were correct. It returned null on 25 and chose a different span on 12. All 96 populated calls opened the intended source and version for each reader. [Call-level measures and trace hashes](results/local-rule-revision.json)

We reproduced every normal span decision for the supervised reader on these populated calls, then inspected its highest-ranked written sentence whenever it selected null. On the 25 answerable misses that sentence yielded the correct response text 17 times and a wrong fact eight times. For the 17 missing-field cases with a null decision, forcing the top written sentence produced four unsupported facts. The other 13 proposals still yielded an abstention through the response grammar. These counterfactuals were scored as text. They identify both kinds of example needed to train the decision to speak a proposed fact. [Written alternatives behind recorded abstentions](results/local-rule-proposals.json)

Candidate 05 remains the live release. These offline replays use one synthetic caller and templated handbooks. The first panel's spoken gains transferred only weakly to the narrower revision.

## Reproduction

Run from the repository root in the local speech PyTorch environment. Each matched fit saves its optimizer every 500 updates. Generated banks, checkpoints, trial traces and WAVs are local to the run. The recipes and scorecards are versioned.

```bash
run=runs/receptionist-paraphrase-01
pkg=experiments.scaling.receptionist.code
python -m "$pkg.paraphrase_data" "$run"
for seed in 7643 18401; do
  python -m "$pkg.paraphrase_fit" "$run" "$seed"
done
for arm in original supervised-7643 agreement-7643 supervised-18401 agreement-18401; do
  python -m "$pkg.paraphrase_review" "$run" "$arm"
  python -m "$pkg.paraphrase_audio" "$run" "$arm"
done
python -m "$pkg.paraphrase_review" "$run" summary
python -m "$pkg.edition_margin_fit" "$run"
python -m "$pkg.edition_margin_fit" "$run" --review
for arm in original supervised-7643 edition-margin; do
  python -m "$pkg.local_revision" "$run" "$arm"
done
python -m "$pkg.local_revision" "$run" summary
python -m "$pkg.local_revision_proposals" "$run"
```
