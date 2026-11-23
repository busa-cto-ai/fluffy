# Inference

## One audio tick

1. Encode the next 1,920 user samples. Apply a signaled revision and collect completed tool events. Each tick samples the available state even if a worker is still busy.
2. Run the causal core with current user codes, previous assistant output, tool status and authorized handles. The speech branch attends to eligible evidence. Empty memory passes the core state through.
3. Generate speech codes or silence. Decode one frame, feed back the committed decision and advance the clock. The action head can independently submit a query from a snapshot of the shared state. A validated read publishes encoded evidence for a later tick. [Session loop](../../experiments/phase_b/remote_policy/code/stream.py) · [WAV replay](../../experiments/phase_b/remote_policy/code/replay.py)

## Interruption and timing

A revision in the WAV harness mutes that tick with a short fade, invalidates earlier requests and keeps dialogue history. The harness supplies the revision tick. Learned interruption detection, acoustic echo control and tracking audio already played by a speaker remain open.

Use `python -m experiments.phase_b.remote_policy.code.replay --help` from the project root for the replay arguments. The first GPU timing trial should record the checkpoint, device, per-run deadline misses and peak frame time with retrieval active. The versioned CPU replay provides the starting comparison. [Replay examples](../../experiments/phase_b/remote_policy/README.md) · [CPU timing](../../experiments/phase_b/remote_policy/results/pcm-01/report.json)
