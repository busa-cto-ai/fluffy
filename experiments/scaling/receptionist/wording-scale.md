# Does training on more ways to mark a handbook rule help?

Two copies of the same 85,393-parameter sentence-ranking head trained for 6,000 additional updates. Each saw the same 384 fictional handbooks, old and new values, default schedules, weekday exceptions, sentence order, and minibatch indices. One encountered four current/obsolete description pairs, the other 24. Each fit rehearsed the same ordinary and archive examples. The text encoder, null decision, token boundaries, listener, retrieval, voice and context limits were fixed. Both used their final checkpoint. [Protocol and wording inventory](data/wording-scale.json)

## Transfer to new handbooks

The assessment used 144 new books, six reserved description pairs, and the 15 combinations of weekday and field. A supported pair succeeds only when the reader selects the exact character span under both assignments of active edition. The written panel supplies the correct request slots. The speech panel starts from 36 recorded English questions. Each is replayed twice, with only the version and its text changed.

| Development outcome | Starting fact ranker | Four description pairs | 24 description pairs |
| --- | ---: | ---: | ---: |
| Exact spans under both editions, 1,738 supported pairs | 947 | 897 | 687 |
| Correct null under both editions, 422 missing pairs | 365 | 365 | 365 |
| Correct spoken fact under both editions, 24 calls | 12 | 12 | 11 |
| Spoken abstention under both editions, 12 calls | 12 | 12 | 11 |
| Correct spoken response to all three deletion conditions, 24 calls | 15 | 15 | 13 |

The 24-pair fit lost 12.1 percentage points in paired span accuracy against the four-pair fit. The 95% interval from resampling whole books within wording families was −15.0 to −9.1 points. This interval covers variation across these books for one seed and six fixed wording families. All readers opened the correct source and version on every new recorded trial. Candidate 05 supplied the same audio output model for every reader. [Written scores and training curves](results/wording-scale-development.json) · [Matched audio and deletion replays](results/wording-scale-replay.json)

## What transferred?

A follow-up changed only the two status descriptions on 60 of the new books. Every request kept its weekday, field, words around the value, sentence order and exact underlying facts. The table counts exact answers under both editions out of 712 supported pairs. The reserved-wording results were checked against the primary reader's normal extraction path for each model.

| Descriptions in the very same books | Starting reader | Four-pair fit | 24-pair fit |
| --- | ---: | ---: | ---: |
| Four pairs seen by both fits | 399 | 487 | 429 |
| Twenty additional pairs seen by the varied fit | 311 | 277 | 364 |
| Six reserved pairs | 377 | 369 | 274 |

Across all 3,476 individual supported revision requests, the starting reader chose an obsolete sentence 223 times, the four-pair fit 293 times, and the 24-pair fit 528 times. All three returned null on the same 862 supported requests. This locates most of the additional errors in distinguishing current from obsolete rules.

The varied fit learned from its additional descriptions and could use them with previously unseen facts. Its advantage disappeared when the same facts carried an unfamiliar description. The follow-up presents equivalent descriptions of the same physical rule during training and tests whether the answer survives a paraphrase. [Matched wording intervention](results/wording-scale-transfer.json) · [Paired training and recorded speech](paraphrase-agreement.md)

## Reproduction

From the repository root in the local PyTorch audio environment, run the following on the laptop GPU.

```bash
run=runs/receptionist-wording-scale-reproduction
python -m experiments.scaling.receptionist.code.wording_scale_data "$run"
python -m experiments.scaling.receptionist.code.wording_scale_fit "$run"
python -m experiments.scaling.receptionist.code.wording_scale_review "$run"
python -m experiments.scaling.receptionist.code.wording_scale_transfer "$run"
python -m experiments.scaling.receptionist.code.wording_scale_audio "$run"
```

The JSON reports are versioned under `results/`. The generated inventories, optimizer checkpoints, weights, marked passages and caller WAVs are local to the run directory.

A fresh run regenerated all 1,952 passage records across the four caches. Both 6,000-update fits reproduced every calibration count and all 54 endpoint tensors exactly with the same training seed. The saved bundles carry different provenance hashes because the source formatting changed between runs. [Repeatability receipt](results/wording-scale-replication.json)
