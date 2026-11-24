# Inference

**0.3 publication.** One background pass over a full READ creates token-level K/V. Every subsequent eligible audio tick can query the cached bank. [Runtime contract](tensor-architecture.md)

**0.2 session loop.** Each tick samples device-ready text banks, advances the speech-only recurrent summary and temporal cache, and predicts speech and an optional tool action. Two workers handle commands and a separate publisher packs text K/V. Revision clears the working set while eligible pins and dialogue survive. Streaming code (`git show fluffy-v0.2:src/fluffy/0.2/fluffy/stream.py`) · State and cutoffs (`git show fluffy-v0.2:src/fluffy/0.2/docs/architecture.md`)

## Fluffy 0.1 baseline

## One audio tick

1. Encode the next 1,920 user samples. Apply a signaled revision and collect completed tool events. Each tick samples the available state even if a worker is still busy.
2. Run the causal core with current user codes, previous assistant output, tool status and authorized handles. The speech branch attends to eligible evidence. Empty memory passes the core state through.
3. Generate speech codes or silence. Decode one frame, feed back the committed decision and advance the clock. The action head can independently submit a query from a snapshot of the shared state. A validated read publishes encoded evidence for a later tick. Session loop (`git show fluffy-v0.1-source:src/fluffy/0.1/fluffy/stream.py`) · WAV replay (`git show fluffy-v0.1-source:src/fluffy/0.1/fluffy/replay.py`)

## Interruption and timing

A revision in the WAV harness mutes that tick with a short fade, invalidates earlier requests and keeps dialogue history. The harness supplies the revision tick. Learned interruption detection, acoustic echo control and tracking audio already played by a speaker remain open.

Use `python -m fluffy.replay --help` from `src/fluffy/0.1/` inside a checkout of `fluffy-v0.1-source` for the replay arguments. The first GPU timing trial should record the checkpoint, device, per-run deadline misses and peak frame time with retrieval active. The versioned CPU replay provides the starting comparison. Replay examples (`git show fluffy-v0.1-source:src/fluffy/0.1/README.md`) · [CPU timing](../../experiments/phase_b/remote_policy/results/pcm-01/report.json)
