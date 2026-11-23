# The first substantial Fluffy training run

## Capability and data budget

The first investment should answer whether an owned policy can generate intelligible, previously unheard short replies, follow unfamiliar spoken requests and recover from an interruption. B1 covers speech quality and relevance. B2 covers corrections during playback. Broad open-domain conversation is a separate target. Kyutai started Moshi with a text-pretrained backbone and reports a seven-million-hour audio collection. That provides perspective on the knowledge a scratch model would need to acquire. [Moshi §§3–4](https://kyutai.org/Moshi.pdf)

The existing B1 corpus contains 46.64 seconds across 11 training sessions and 26.24 seconds across six held-out sessions. Its 550-step recipe cycles through the training set 50 times. Reserve it for wiring, overfit and generated-feedback regression checks. The following figures are **proposed acquisition and exposure budgets**. The substantial corpora have yet to be assembled. [B1 inventory](../../../../experiments/phase_b/b1_speech/README.md)

| Stage in the runner | First budget and supervision | Decision before continuing |
| --- | --- | --- |
| `continuation` | One pass over 5,000 unique English speech hours across speakers and recording conditions. Predict eight next-frame Mimi codes. Optionally predict words at annotated end ticks. Shortlist an aligned or alignable subset of People's Speech and supplement underrepresented speech with Libri-Light. | Compare a held-out codec reconstruction with a continuation generated from a short prefix. Listen for intelligibility, repetition and collapse. Run the same small downstream adaptation on candidate checkpoints to measure transfer. |
| `duplex` | Start with 40 hours of consented target voice and 300 hours of synchronized, separately recorded conversational channels. Pair target-voice solo clips with an actual silence track. Preserve both sides, pauses and backchannels in dialogue. Fisher is a candidate for timing. Its telephone bandwidth leaves a separate need for high-quality voice recordings. | Decode unseen paired sessions with generated assistant feedback. Count premature starts, false interruptions and failures to stop during genuine corrections. |
| `instruction` | Target 50,000 distinct short spoken QA, clarification and repair trajectories. Mix in duplex and silence controls. Collect a human-recorded subset. Vary the answer within a phrasing and the phrasing for a given answer. | On novel speakers and answer compositions, score what a blind listener actually hears. Include ambiguous prompts with an expected clarification. |
| `evidence` | Supply timestamped, authorized retrieval results using recorded actions. Pair each question with swapped, withheld and stale records. Supervise speech from available evidence. | The spoken fact must follow the returned value and appear after publication. Check the no-tool panel again. |
| `tools` | Enable supervised operation, query and READ-address choices on the same family of trajectories. Include misleading candidates, late results and no-call turns. Scale by distinct successful calls, repairs and hard negatives. | Score end-to-end grounded answers, wrong selections, false calls and 80 ms deadlines jointly. |

Freeze train, development and final test assignments before segmentation or synthesis. Track source, speaker, recording, prompt family, rights, voiced duration and synchronized session duration. Keep variants together across **all stages**. The runner checks indexed session and group overlap within each invocation. The dataset builder owns cross-stage splits and speaker/wording separation. Report unique hours and repeated exposure separately. [People's Speech](https://mlcommons.org/datasets/peoples-speech/) · [Libri-Light](https://github.com/facebookresearch/libri-light) · [Fisher English](https://catalog.ldc.upenn.edu/LDC2004S13)

## Model and compute decisions

Use the **275M policy** as the first serious candidate and **84M** as a control. Both start with random owned weights and the same pretrained, frozen 79.3M Mimi codec. Transfer the selected policy between stages. The training-only word classifier supplies a local lexical signal. Broad reasoning would require additional linguistic supervision. An owned text-policy warm start or a compatible pretrained language backbone is a separate controlled experiment. JEPA, unrestricted text pretraining and execution-reward training remain proposals in the full curriculum. [Specification §§7–9](../../../../Retargetable_Speech_Native_Tool_Models_Consolidated_v0.2.md#8-training-curriculum)

| Preset | Policy parameters | Temporal layers × width | Query / KV heads |
| --- | ---: | ---: | ---: |
| pilot | 83,967,366 | 12 × 768 | 12 / 4 |
| 275m | 274,756,742 | 24 × 1,024 | 16 / 4 |
| 490m | 490,019,718 | 28 × 1,280 | 20 / 4 |

Use identical shuffled data, global sessions per update, precision, evaluation panels and exposure for the size comparison. Record GPU-hours as well. Compare learning curves around 250, 1,000 and 5,000 exposure hours on the same schedule. Size changes require independent runs. The 128-tick direct attention window spans 10.24 seconds on all three presets. Probe longer dependencies separately because only the recurrent state persists beyond that window.

- If both training and development scores keep improving, extend exposure and add fresh hours. Compare fresh data with another pass at equal exposure. Expand toward the spec's 20,000–50,000 unique broad hours after demonstrating downstream transfer.
- If training improves while held-out scores stall, prioritize speaker, acoustic, intent or answer coverage according to the failure slice. If 275M beats 84M on held-out speech at equal exposure and the curves still improve, trial 490M. Measure batch-one paced inference before selecting it.
- If audio is fluent and answers are irrelevant, compare matched runs with and without lexical supervision, improve the spoken instruction pairs, and test a language warm start. Scaling the residual codec predictor can lower perplexity while leaving question understanding unchanged.
- If teacher-forced metrics improve while generated speech collapses, audit target shifts and voiced masks, compare oracle versus generated feedback, then trial training on model-generated histories. If B2 alone fails, add real overlap, backchannel and repair sessions. Keep B3/B4 behind these behavioral gates.

Proposed first decision panel: 100 unseen short questions balanced across answer types, 50 listening/backchannel controls and 50 corrections delivered during actual assistant speech. As provisional feasibility targets, require 90/100 intelligible, 80/100 semantically correct, at most 2/50 premature replies on controls, and at least 40/50 corrected answers. Report stop delay from user interruption onset to **last audible assistant audio**, p95 tick processing time and missed playout deadlines. Compare the frozen Moshi and hosted cascade on the same items. Set acceptable stop delay and missed-frame rate with a live listener before model selection. Use a separate confirmation panel and publish denominators and uncertainty.

## Run on a remote host

Run commands from `src/fluffy/0.2` with the release dependencies. A mono JSONL row has `session_id`, `group`, `wav` and optionally `words` as a list of `{"end_tick": 12, "word": "hello"}`. Supply a training vocabulary JSON array beginning with `"<unk>"` via `--vocab` for labeled mono recordings. Untimed transcripts need offline alignment first. Each paired manifest follows the existing `fluffy.prepare` schema. Prepare each split independently.

```bash
python -m fluffy.shards --mono-manifest data/continuation/train.jsonl --out data/continuation/train --device cuda
python -m fluffy.shards --mono-manifest data/continuation/dev.jsonl --out data/continuation/dev --device cuda
python -m fluffy.prepare data/duplex/train.jsonl --out data/paired-train --device cuda
python -m fluffy.shards --index data/paired-train --out data/duplex/train
```

Start with a 4-H100 profile. Set the number of steps from the actual indices. The example assumes prepared `data/<stage>/{train,dev}` and 4 sessions per rank with 2 accumulation groups. On 8 GPUs, compare with 4 sessions per rank and 1 group to preserve the global batch. Split long mono recordings into comparable clips at source boundaries before indexing. Preserve state, track synchronization and event dependencies within a dialogue session.

```bash
world=4
batch=4
accumulate=2
stage=continuation
data_args=(--train-data "data/$stage/train" --val-data "data/$stage/dev")
budget=$(python -m fluffy.budget --train-data "data/$stage/train" --world "$world" \
    --batch "$batch" --accumulate "$accumulate" --passes 1)
steps=$(python -c 'import json,sys; print(json.load(sys.stdin)["steps"])' <<< "$budget")
launch=(torchrun --standalone --nproc-per-node "$world" -m fluffy.train_stage
    --config experiments/275m.json --stage "$stage" "${data_args[@]}"
    --batch "$batch" --accumulate "$accumulate" --chunk 128 --steps "$steps"
    --warmup "$((steps / 50))" --keep-every 1000)
"${launch[@]}" --out runs/preflight --check-only --val-sessions 16
"${launch[@]}" --out runs/mono --stop-after 200 --sample-wav data/continuation/dev-prefix.wav
"${launch[@]}" --out runs/mono --resume --sample-wav data/continuation/dev-prefix.wav
```

The 200-update profile assumes a substantial index and a longer planned schedule. Record throughput after warmup, peak memory, padding, I/O, validation and save time. For the next stage change `--stage`, train/dev indices, budget and output directory. Pass `--init runs/mono/best.pt` or a retained checkpoint selected using generated audio. `--init` transfers compatible weights and resets the optimizer, learning rate and data cursor. `--resume` restores the existing stage including optimizer and shuffle position. Preserve the planned `--steps` when resuming. A longer schedule after completion is a new weight-initialized run. Select learning rate on development data for each adaptation. Retain earlier paired tasks by listing their indices alongside the new paired data.

The explicit PyTorch loop follows nanoGPT's pre-normalized causal blocks, batched attention, AdamW parameter groups, gradient accumulation, warmup and cosine decay, sampling and checkpoints. Fluffy carries bounded KV and recurrent state per session. Its speech and sparse action losses each use their own eligible target count across the entire distributed update. Blind samples use mono continuation for the first stage and generated-feedback duplex replay for subsequent stages. [nanoGPT model](https://github.com/karpathy/nanoGPT/blob/master/model.py) · [nanoGPT trainer](https://github.com/karpathy/nanoGPT/blob/master/train.py)

## Time estimate and verification

At 12.5 ticks/s, 5,000 hours is 225M temporal ticks. Eight codebooks give up to 1.8B correlated code targets per pass. All books share a temporal state. At 5,000 **aggregate measured valid ticks/s**, one pass takes 12.5 training hours. At 2,000 it takes 31.25 hours. These are conditional examples. Additional passes scale linearly at constant throughput. Profile each later stage separately and add codec preparation, validation, sampling and checkpoint overhead. Compute total GPU-hours as wall hours × device count. Benchmark 4 and 8 GPUs at equal global batch and report scaling efficiency before booking the longer run.

`fluffy.budget` reports indexed hours, expected exposure and updates from the number of whole sessions per distributed step. Add `--ticks-per-second` using measured aggregate throughput. Padding is excluded from the tick counter. Periodic JSONL metrics include separate loss components and counts, gradient norm, learning rate, valid ticks/s and cumulative exposure. Audit generation and semantic correctness alongside held-out codec perplexity.

```bash
python -m evals.check --pilot
python -m evals.scaling
torchrun --standalone --nproc-per-node 2 -m evals.scaling
python -m evals.stage_io
```

Single-process and two-process CPU gradients matched the independent per-session reference for all five stages. The I/O rehearsal checks four stage transfers, data-cursor and optimizer-state restoration using a test double, and detection of shard corruption. CUDA/NCCL throughput, optimizer convergence and conversational quality await remote testing. [Single-process result](../evals/scaling-01/local.json) · [Distributed result](../evals/scaling-01/gloo.json)
