# Selecting an applicable handbook sentence

## Can changing the null decision improve the spoken answer?

A selected span can already produce “I don’t know” when its text cannot be rendered as the requested field. This occurred for 300 of the 384 requested-field deletions used for training. The revised support fit trains the null decision on the 84 remaining deletion proposals and on correctly extractable supported spans. It uses the same recorded features, support-head architecture, seed and 5,000 updates as the previous fit. Every ranking and extraction weight stays frozen. [Protocol](data/response-support.json) · [Training and response scoring](code/response_support.py)

The calibration rule retained the original reader. The best trained diagnostic came from update 500. On 96 previously reviewed development handbooks, complete response triplets scored 54 for the original reader, 46 for the earlier support fit and 50 for this fit. Each triplet requires exact supported extractions before and after an unrelated deletion, plus an abstention after deleting the requested fact. With the candidate 05 voice and 24 recorded requests, the new fit raised spoken abstentions from 18 to 20. Correct supported replies fell from 39/48 to 35/48 and complete spoken triplets from 15/24 to 12/24. [Text decisions](results/response-support-development.json) · [Recorded calls and edition replays](results/response-support-replay.json)

## Where does the reader lose the fact?

The diagnostic uses 48 new fictional handbooks, four new status-description pairs and both assignments of active edition. It queries all 15 weekday/field combinations with the correct request slots. All interventions operate on the same published bank. Excluding obsolete sentences suppresses only their output logits. Providing the gold sentence supplies its index while the model still selects the start and end tokens.

| Exact written span under both editions, out of 576 supported request pairs | Normal inference | Exclude obsolete sentences | Provide gold sentence |
| --- | ---: | ---: | ---: |
| Candidate 05 reader | 202 | 371 | 576 |
| Fact-ranking reader | 212 | 387 | 576 |
| Response-support reader | 185 | 350 | 576 |

Edition selection accounts for many errors. Even with all obsolete sentences suppressed, the fact ranker missed at least one edition on 189 pairs. Once given the applicable sentence, it extracted the exact value on every supported request. This comparison supplies privileged information during scoring. It measures a ceiling for these synthetic schedules. [Handbook inventory](data/reader-ceilings.json) · [Per-wording outcomes and fingerprints](results/reader-ceilings-development.json)

## Can the existing learned status score reproduce the oracle?

We calibrated 13 thresholds on the fact ranker's learned sentence-status logit. A threshold can exclude a sentence after ranking. It leaves the null logit, the order among surviving sentences, and the token-boundary scores intact. Calibration retained the unfiltered model. Its 614/723 supported revision pairs fell to 601 for the best filter that changed any calibration choice, at threshold −1. [Protocol](data/edition-filter.json) · [Inference implementation](code/edition_filter.py)

On a further 32 new handbooks with four additional wording pairs, the unfiltered reader extracted both revised values exactly on 123/384 supported pairs. The filter achieved 93/384 and changed 175 of 960 sentence-or-null decisions. The test verified those decisions against normal reader inference for every request. With the English microphone recordings, complete deletion triplets fell from 15/24 to 11/24 and supported questions answered correctly under both revisions from 12/32 to 9/32. Calibrating a cutoff on the current status representation did not realize the oracle gain. The next learning target is to distinguish current and superseded versions of the same weekday rule across unfamiliar wording. [New handbook scores](results/edition-filter-development.json) · [Recorded speech comparison](results/edition-filter-replay.json)

## Reproduction

Run from the repository root in the local speech environment. The support study reuses the admitted caches and fact-ranking checkpoints described in the experiment index. Training the null head runs on CPU. The waveform replays use the laptop GPU.

```bash
run=runs/receptionist-response-support-01
python -m experiments.scaling.receptionist.code.response_support "$run"
python -m experiments.scaling.receptionist.code.response_support "$run" --replay
python -m experiments.scaling.receptionist.code.reader_ceilings runs/receptionist-reader-ceilings-01
run=runs/receptionist-edition-filter-01
python -m experiments.scaling.receptionist.code.edition_review "$run"
python -m experiments.scaling.receptionist.code.edition_review "$run" --replay
```
