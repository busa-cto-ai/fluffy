# Evaluation

| Question | Fluffy 0.1 observation | What it establishes |
| --- | --- | --- |
| Can audio advance while retrieval is pending? | The harness held a worker for eight ticks, issued a revision and discarded the stale completion. All 14 structural checks passed on the small preset. [Report](../../experiments/phase_b/remote_policy/results/source-keys-01/report.json) | The causal schedule, bounded cache and evidence handoff work in replay. |
| Can the reader distinguish who supplied a fact? | Reassigning two excerpts between source IDs changed the speech-branch state with source-aware keys. Reordering intact records preserved the read within tolerance. [Source swap](../../experiments/phase_b/remote_policy/results/source-keys-01/report.json) | The reader can represent a source–fact association. |
| Does the untrained policy prefer matching evidence? | With recorded speech history fixed, matching evidence beat swapped evidence on one of two held-out answers. [Paired scores](../../experiments/phase_b/remote_policy/results/heldout-pair-01/report.json) | A numerical baseline for later checkpoints. Generated speech requires separate scoring. |
| Did the waveform replay meet the deadline? | The earlier small CPU preset emitted 88 frames and exceeded 80 ms on 85. [Timing trace](../../experiments/phase_b/remote_policy/results/pcm-01/report.json) | Real-time performance on the training GPU remains unmeasured. |

Run the following from the project root in the pilot’s PyTorch environment. Both commands write a new result directory and take zero optimizer steps.

```bash
python -m experiments.phase_b.remote_policy.code.check
python -m experiments.phase_b.remote_policy.code.score_pair --untrained-smoke \
  --data experiments/phase_b/remote_policy/data/heldout --pair early late
```

**Phase B acceptance.** In a free-running dialogue, interrupt an audible answer with a corrected identifier while a lookup is pending. Record whether capture continues, when playback stops, which source is accepted, the first supported fact the assistant speaks, and frame deadline misses. Repeat with swapped and withheld evidence and a no-search turn. [Phase criteria](../../plan.md)
