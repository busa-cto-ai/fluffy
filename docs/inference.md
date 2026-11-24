# Streaming inference

The session advances once per 1,920 samples of 24 kHz user audio. A tool worker can finish between ticks. Its result becomes available to the model when a complete, eligible text bank is ready at a tick boundary. [Session loop](../src/stream.py) · [Layer and publication diagrams](architecture.md)

## One audio tick

1. Frozen Mimi encodes the user frame. The session applies any signaled revision, collects tool completions and samples the published context.
2. The causal core combines the new user codes with previous assistant output, dialogue state and tool status. The speech branch queries standing context and working READ evidence. The action branch can inspect the SEARCH directory and dispatch a worker.
3. The speech head chooses voice or silence. The depth decoder predicts eight audio codes. The session commits its output as feedback for the next tick while input capture continues. [Speech and action heads](../src/model.py)

## Replay and interruption

Run `python -m src.replay --help` from the repository root. Use an admitted 24 kHz mono PCM16 input and reviewed English role, concepts and pack. [Offline replay admission](../datasets/review/README.md) The replay accepts a scripted revision tick, mutes that tick and invalidates superseded work while retaining dialogue history. Verify learned interruption detection, echo handling and actual speaker playout separately in a live trial. [WAV replay](../src/replay.py)

For timing, record the device, checkpoint, missed deadlines and processing times with retrieval active. For evidence, record backend completion and the first tick that acquired its bank. These measure different parts of the delay. [Evidence replay](../evals/evidence_panel.py)
