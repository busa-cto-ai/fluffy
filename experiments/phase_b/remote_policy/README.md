# Remote speech-policy reference

This is the first trainable reference for the loosely coupled design in §3. A shared causal Transformer advances on every 80 ms user frame. Its tool-action gate reads that state directly. On the speech branch a gated residual can attend to keys and values published by a separate evidence worker. An empty memory or disabled read passes the state through exactly. Both branches receive the next tick’s committed assistant history, so speech influenced by evidence can affect later actions.

## First run configuration

| Component | Selected setting |
| --- | --- |
| Codec | Frozen Mimi from the project’s pinned Phase A checkpoint. 24 kHz mono, 1,920 samples per tick, eight codebooks with 2,048 entries each. Separate encoder streams for user and assistant training tracks. |
| Owned policy | Random initialization, width 768, 12 temporal blocks, 12 query heads and four KV heads. Rotary positions and a sliding 128-tick window per layer. A 64-tick training chunk carries detached KV caches into the next chunk. |
| Speech | A binary speech/silence head and a within-frame GRU generate primary then residual codes. At tick *t* the temporal input contains only committed output through *t−1*. At depth *k* the predictor can see only earlier codebooks in the frame. Muted frames feed back a reserved silence symbol. |
| Tools | The gate selects no action, `SEARCH` or `READ`. A separate GRU decodes the constrained argument from a snapshot. A two-worker fixture validates calls against its logistics pack. A read uses a previously returned source and version. The core observes pending/completion/failure status and available handles. |
| Evidence | A byte-level GRU encodes up to 96 UTF-8 bytes per excerpt. At most two versioned excerpts are visible. The worker adds an encoding of the validated source ID to each excerpt key and publishes the keys and values once. One gated read follows the last temporal block on the speech branch. Set `source_keys` to `false` for the original text-only control. |
| Accounting | 83,222,663 trainable policy parameters and 79,308,609 frozen codec parameters, totaling **162,531,272**. The remote preset was counted on PyTorch’s meta device. Accelerator memory use and timing require measurement. |

The example implements two shipment IDs and a fixed query template. Timestamped precision spans, open-string query generation, longer-lived recurrent session memory, acoustic echo cancellation and learned revision detection remain open. The WAV replay accepts a revision tick from the harness. The new policy has random weights until a remote fit. Port 9004 remains the independently trained microphone baseline.

## Run on the training machine

From the repository or unpacked bundle root, use a Python environment with the accelerator build of PyTorch. The structural check and pre-encoded training fixture only import PyTorch and the included project modules. The tested local version was PyTorch 2.9.1 on Python 3.12. The trainer targets one accelerator per process.

```bash
exp=experiments/phase_b/remote_policy
mod=experiments.phase_b.remote_policy.code
python -m "$mod.check"
python -m "$mod.train" --data "$exp/data/fixture" --config "$exp/data/pilot.json" \
  --device cuda --steps 4 --save-every 2 --out "$exp/results/remote-smoke"
python -m "$mod.train" --data "$exp/data/fixture" --config "$exp/data/pilot.json" \
  --device cuda --steps 8 --save-every 2 --out "$exp/results/remote-smoke" --resume
```

The four included sessions are a wiring fixture. They cover an original answer, a swapped fact for identical user audio, withheld evidence, and a correction with a late obsolete result. Four optimizer steps exercise allocation, loss, checkpoint and resume. A conversation-quality run needs separate training and evaluation trajectories with many input speakers and one assistant voice.

Each seeded pass visits every session once in shuffled order. Resuming mid-pass restores the remaining order. Each optimizer step covers one session and predicts speech activity, codec codes on active ticks, tool action and argument. Losses are normalized across the session. Checkpoints carry configuration, dataset digest, step, model and optimizer. The trainer verifies the selected session’s hash and publishes checkpoints by atomic rename. Increase the target step count when resuming.

## Pre-training controls

Keep `data/fixture` for the wiring run. Reserve `data/heldout` for evaluation. Its five synthetic sessions use an AWB user voice, full-sentence wording absent from the fixture and the same SLT assistant voice. Three sessions share the user request and vary the tool outcome (07:20, 18:50 or lookup failure). One incidental mention and one explicit no-lookup request carry zero tool labels. Both still contain a spoken acknowledgement. These give the action gate a false-lookup test. A broader corpus needs independent speakers, wording families and correction recordings in each split.

The paired diagnostic scores each recorded answer under matching evidence, swapped evidence and a closed read. It holds user audio, committed assistant history, runtime status and target codes fixed within each comparison. It averages primary-code negative log likelihood over voiced ticks where the changed record is visible. A positive swapped-minus-matching score favors matching evidence. Use the held-out pair at checkpoint evaluations and score the generated words separately. The untrained run is a numerical baseline. [Held-out panel](data/heldout/index.json) · [Untrained scores](results/heldout-pair-01/report.json)

```bash
python -m "$mod.score_pair" --data "$exp/data/heldout" --pair early late --untrained-smoke
python -m "$mod.score_pair" --data "$exp/data/heldout" --pair early late \
  --checkpoint "$exp/results/remote-smoke/last.pt" --device cuda
```

To regenerate the held-out recordings, use `python -m "$mod.demo" --panel heldout --out "$exp/data/local/heldout-wavs"` and pass its manifest to the preparation command below.

## Prepare real trajectories

Use synchronized, equal-length 24 kHz mono PCM16 tracks and one JSON object per session in a JSONL manifest. WAV paths are relative to the manifest. `speech_intervals` are half-open assistant output intervals in codec ticks. `actions` are prediction targets carrying tick, ID, epoch, op and argument. `events` are observations with an explicit first-visible tick. An issued request becomes observable after its prediction tick. An evidence event uses the tick when authorized, encoded data became available. At a tie a revision takes precedence. The preparation command resets the frozen codec between tracks, pads a partial final tick and writes portable PyTorch shards plus their hashes. The demo command writes a complete manifest showing the schema.

For WAV preparation and replay add the existing Phase A codec environment (tested moshi 0.2.13, NumPy 2.2.6 and huggingface-hub 0.36.2). The first codec load needs the pinned Mimi tokenizer weights in the Hugging Face cache or download access. The scripted fixture generator also uses FFmpeg with Flite.

```bash
python -m "$mod.demo" --out "$exp/data/local/wavs"
python -m "$mod.prepare" "$exp/data/local/wavs/manifest.jsonl" \
  --device cuda --out "$exp/data/local/codes"
python -m "$mod.replay" "$exp/data/local/wavs/repair-user.wav" \
  --checkpoint "$exp/results/remote-smoke/last.pt" --device cuda --paced --revision-tick 24
```

The replay writes one PCM output frame per input tick and a timing/event report. Its bounded event log is diagnostic. A failure or timeout reported by a backend becomes a tool-status observation. This fixture has no external retrieval service or production timeout scheduler.

## Local verification

The lightweight check compares streamed and chunked predictions after cache rollover, changes evidence while holding audio history fixed, checks target shifts and gradients, and holds a fixture worker behind a barrier while the audio clock advances. It never takes an optimizer step. These checks establish causal wiring. Correct grounded speech after training requires a free-running replay and scoring the spoken fact.

All 12 structural checks passed on the small CPU preset. The audio loop advanced eight ticks while a worker was held and discarded the obsolete result after a revision. In a separate FP32 replay with two CPU threads, the untrained preset and frozen codec produced 88 output frames. Processing exceeded 80 ms on 85 frames and peaked at 126.6 ms. Measure the same path on the training GPU before scheduling a live trial. [Structural results](results/acceptance/report.json) · [PCM timing](results/pcm-01/report.json)

The source-key revision passed 14 checks, including the original 12. With the same weights and the same two excerpt texts, reassigning those texts between shipment IDs changed the speech-branch state by at most 0.00457 with source keys and 0.00000024 with text-only keys. Reordering two intact records preserved the read within numerical tolerance. This checks that the model can represent the association. Learning to choose the correct source is a later evaluation. [Source binding and sampling checks](results/source-keys-01/report.json)
