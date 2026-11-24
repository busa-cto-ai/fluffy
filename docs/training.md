# Training

The next run is B1, a no-tool speech diagnostic. Its prepared data contains 11 training sessions and six held-out sessions. Check that the assistant can hear a choice, say the corresponding word and remain quiet on listening controls. The 85.01-hour LibriSpeech training partition is a multi-reader source pool pending English review. Use reviewed multi-speaker examples on the input side. All speech output targets, including mono continuation targets, must come from the same selected English voice across splits. The single-voice and duplex training selections remain open. [Source splits and usage limits](../datasets/librispeech/README.md) [B1 launcher and scoring](../experiments/phase_b/b1_speech/README.md) · [Dataset inventory](../datasets/README.md)

Run the [CPU admission check](../datasets/review/README.md) on every proposed source and codec split before booking a training host.

## Inputs and learning signals

Each paired trajectory contains synchronized user and assistant codec frames. At tick `t`, the model receives the current user frame, previously committed assistant output and the tool state visible by that tick. Continuation predicts audio codes and can use transcript alignment. Duplex and instruction examples supervise listening and speaking. Grounded trajectories add evidence and tool decisions. SEARCH teaches query bytes. READ teaches search slot, document slot and section. [Stage objectives](../src/stages.py) · [Trajectory compiler](../src/trajectory.py)

## Run order

1. Use the prepared B1 diagnostic to check checkpoint/resume and listen to free-running answers on both splits. For a substantial fit, select the speech initialization and hold out user speakers, recording sessions and prompt families before encoding. Use the same assistant speaker in all three splits. Keep variants of the same example together.
2. Establish intelligible no-tool speech (B1), then interrupt an audible answer and score the corrected reply (B2). Measure voiced time, premature speech and missed 80 ms deadlines alongside loss.
3. Supply original, swapped and withheld READ passages (B3). For the encoder comparison, transfer the same speech initialization into both arms and match training exposure. Enable learned asynchronous SEARCH and READ only after the supplied-evidence test (B4). [Checkpoint transfer and replay commands](../src/README.md) · [Phase gates](../plan.md)

For a scaling run, choose a model preset and budget from the prepared indices and measured valid ticks per second. Record the Git commit, split hashes, preset, parent checkpoint and global batch. Compare held-out speech at matched exposure. [Presets](../src/presets) · [Stage budget calculator](../src/budget.py) · [Distributed trainer](../src/train_stage.py)
