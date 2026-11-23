# Training

**Status at 0.1.** The owned policy has zero optimizer steps. The laptop is used for architecture and data checks. The first fit is planned for a separate GPU machine. [Verified baseline](../../experiments/phase_b/remote_policy/results/source-keys-kit/verification.json)

## Inputs and objective

Each trajectory contains synchronized user and assistant codec tracks, speech intervals, action targets and tick-indexed tool observations. At tick `t`, the trainer conditions on the current user frame, assistant output through `t−1` and eligible tool state. AdamW updates the policy from speech activity, voiced codec codes, tool action and argument losses. A seeded pass visits each session once. The default 64-tick chunks carry detached causal caches within a session. [Trajectory compiler](../../experiments/phase_b/remote_policy/code/trajectory.py) · [Trainer](../../experiments/phase_b/remote_policy/code/train.py)

## Experiment order

1. Use the four wiring sessions for a remote four-step allocation and checkpoint test. Resume to eight steps to check continuity. Keep the five-session held-out panel for evaluation. [Wiring data](../../experiments/phase_b/remote_policy/data/fixture/index.json) · [Evaluation data](../../experiments/phase_b/remote_policy/data/heldout/index.json)
2. Before a substantive fit, select the core initialization and build speaker- and wording-disjoint splits. Keep each recording and its fact-swap variants together. Include many input voices, one assistant voice, no-search turns and corrections during speech.
3. Establish intelligible no-tool speech and silence (B1). Exercise interruption during actual output (B2), test supplied evidence with a matched fact swap (B3), then enable learned asynchronous calls (B4). Retain the no-tool control throughout. [Curriculum and GPU commands](../../experiments/phase_b/remote_policy/README.md) · [Milestones](../../plan.md)
