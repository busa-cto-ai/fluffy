# Training

The B1–B4 feasibility runs are complete. The receptionist scaling study trains against unfamiliar callers and revised schedules using one American-English reference voice. The 85.01-hour LibriSpeech training partition requires English admission per utterance. The complete-schedule listener used 29 of its recordings for an auxiliary word task. The production voice and production training splits remain unassigned. [Receptionist study](../experiments/scaling/receptionist/README.md) · [Source splits and usage limits](../datasets/librispeech/README.md) · [Dataset inventory](../datasets/README.md)

Run the [CPU admission check](../datasets/review/README.md) on every proposed source and codec split before booking a training host.

The field-binding study fits opening, closing and room pointers on 528 training schedules, then trains two sentence classifiers against field and status labels. Facts enter through the published READ at inference. The paired comparison holds out combinations of phrases separately from the phrases themselves. [Curriculum, checkpoints and held-out interventions](../experiments/scaling/receptionist/field-binding.md)

The telephone listener comparison holds its speech backbone fixed and varies the supervision at the request head. Its three matched runs compare additional updates on the earlier questions, new conversational wording and an auxiliary spoken-word loss. [Training data and caller verification](../experiments/scaling/receptionist/telephone-listener.md)

An optional schedule-action head learns whether to run SEARCH at a caller endpoint. Its four checkpointed fits compare sources of negative speech and retention of earlier single-field questions. The evaluation replays human callers against five handbook editions and measures missed questions alongside unnecessary lookups. [Training, controls and operating thresholds](../experiments/scaling/receptionist/recorded-fields.md)

## Inputs and learning signals

Each paired trajectory contains synchronized user and assistant codec frames. At tick `t`, the model receives the current user frame, previously committed assistant output and the tool state visible by that tick. Continuation predicts audio codes and can use transcript alignment. Duplex and instruction examples supervise listening and speaking. Grounded trajectories add evidence and tool decisions. SEARCH teaches query bytes. READ teaches search slot, document slot and section. [Stage objectives](../src/stages.py) · [Trajectory compiler](../src/trajectory.py)

## Feasibility training sequence

1. Use the prepared B1 diagnostic to check checkpoint/resume and listen to free-running answers on both splits. For a substantial fit, select the speech initialization and hold out user speakers, recording sessions and prompt families before encoding. Use the same assistant speaker in all three splits. Keep variants of the same example together.
2. Establish intelligible no-tool speech (B1), then interrupt an audible answer and score the corrected reply (B2). Measure voiced time, premature speech and missed 80 ms deadlines alongside loss.
3. Supply original, swapped and withheld READ passages (B3). For the encoder comparison, transfer the same speech initialization into both arms and match training exposure. Enable learned asynchronous SEARCH and READ only after the supplied-evidence test (B4). [Checkpoint transfer and replay commands](../src/README.md) · [Phase gates](../plan.md)

For a scaling run, choose a model preset and budget from the prepared indices and measured valid ticks per second. Record the Git commit, split hashes, preset, parent checkpoint and global batch. Compare held-out speech at matched exposure. [Presets](../src/presets) · [Stage budget calculator](../src/budget.py) · [Distributed trainer](../src/train_stage.py)
