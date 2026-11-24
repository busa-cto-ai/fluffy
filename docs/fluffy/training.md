# Training

**0.3 B3 training.** Transfer a matching 0.2 speech checkpoint, then train the pretrained passage backbone and learned K/V projection through grounded speech losses. Match the two arms on source splits, exposure and evaluation. [Transfer and staged training](../../src/fluffy/README.md)

For the first substantial fit, use the staged trainer and compare 84M and 275M at matched audio exposure. Corpus budgets, stage commands, checkpointing and scaling criteria (`git show 5e54b47:src/fluffy/0.2/docs/scaling.md`)

**0.2 training path.** Seven loss terms cover voice activity, voiced codec prediction, operation, query bytes, search ID, document slot and section. The compiler replays observed cutoffs and source lifetimes. A zero-step backward check reached all 105 named parameter tensors on the small preset. Use the versioned instructions for remote training and resume. Trainer and data (`git show fluffy-v0.2:src/fluffy/0.2/README.md`) · Audit (`git show fluffy-v0.2:src/fluffy/0.2/evals/context-01/report.json`)

## Fluffy 0.1 baseline

**Status at 0.1.** The owned policy has zero optimizer steps. The laptop is used for architecture and data checks. The first fit is planned for a separate GPU machine. [Verified baseline](../../experiments/phase_b/remote_policy/results/source-keys-kit/verification.json)

## Inputs and objective

Each trajectory contains synchronized user and assistant codec tracks, speech intervals, action targets and tick-indexed tool observations. At tick `t`, the trainer conditions on the current user frame, assistant output through `t−1` and eligible tool state. AdamW updates the policy from speech activity, voiced codec codes, tool action and argument losses. A seeded pass visits each session once. The default 64-tick chunks carry detached causal caches within a session. Trajectory compiler (`git show fluffy-v0.1-source:src/fluffy/0.1/fluffy/trajectory.py`) · Trainer (`git show fluffy-v0.1-source:src/fluffy/0.1/fluffy/train.py`)

## Experiment order

1. Use the four wiring sessions for a remote four-step allocation and checkpoint test. Resume to eight steps to check continuity. Keep the five-session held-out panel for evaluation. Wiring data (`git show fluffy-v0.1-source:src/fluffy/0.1/datasets/fixture/index.json`) · Evaluation data (`git show fluffy-v0.1-source:src/fluffy/0.1/datasets/heldout/index.json`)
2. Before a substantive fit, select the core initialization and build speaker- and wording-disjoint splits. Keep each recording and its fact-swap variants together. Include many input voices, one assistant voice, no-search turns and corrections during speech.
3. Establish intelligible no-tool speech and silence (B1). Exercise interruption during actual output (B2), test supplied evidence with a matched fact swap (B3), then enable learned asynchronous calls (B4). Retain the no-tool control throughout. Curriculum and GPU commands (`git show fluffy-v0.1-source:src/fluffy/0.1/README.md`) · [Milestones](../../plan.md)
