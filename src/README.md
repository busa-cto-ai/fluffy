# Running Fluffy

The PyTorch policy adds a pretrained bidirectional passage Transformer before audio cross-attention. Its pilot policy has 88.24M parameters. The speech core still runs on an 80 ms clock. [Architecture and learnable components](../docs/architecture.md) · [Structural audit](../evals/evidence-01/report.json)

For the live B4 retrieval trial, prepare the B4 release and run `python -m experiments.phase_b.b4_retrieval.code.serve --model-dir models/weights/b4-handbook-v1`. Open `http://localhost:9023`. Ask for Friday office hours, then interrupt with a badge question. The page shows the generated query, ranked candidates and selected source. [Weights and restore commands](../models/README.md) · [Setup, training and verified trials](../experiments/phase_b/b4_retrieval/README.md)

For live B3 conversation on the laptop, run `python -m experiments.phase_b.b3_evidence.code.serve` and open `http://localhost:9021`. Supply, swap or withhold an English excerpt while the microphone is active. [Trained checkpoints, reproduction and spoken-answer results](../experiments/phase_b/b3_evidence/README.md)

For B1 output-only synthesis, use the trained content head and frozen Mimi. The text and embedding entry points, supported English inventory, checkpoint recipe and held-out results are in the [content-to-speech experiment](../experiments/phase_b/content_speech/README.md).

[Dataset inventory, listening samples, training manifests and download strategy](../datasets/README.md)

## Prepare and verify

Run these commands from the repository root with Python 3.12. Fetch the public evidence weights once on a networked machine. The loader verifies the revision's SHA-256 for its vocabulary, configuration and safetensors weights and requires all backbone parameters to load. The default cache is `work/bert-tiny/`. For an offline host, copy those three files and set `FLUFFY_BERT_DIR` to their directory. Waveform runs also require the pretrained Mimi checkpoint.

```bash
python -m pip install -r requirements-audio.txt
python -m src.evidence
python -m evals.check --pilot
python -m evals.scaling
python -m evals.stage_io
```

## Train and resume remotely

Use the same sharded codec trajectories and the same split for both encoders. Begin from a speech-capable B1/B2 policy. The upgrade copies every shared weight, initializes BERT from its pinned weights and initializes a new passage K/V projection. It records the parent digest. Each release has its own checkpoint format and optimizer. The existing five stages run through `src.train_stage` and continue to support sampler and optimizer resume. Set `--config` to match the policy dimensions in the parent. The command below is a preflight using operator-provided data.

```bash
python -m src.upgrade /path/to/v02-speech.pt --out runs/from-v02
python -m src.train_stage --stage evidence --config src/presets/pilot.json \
  --init runs/from-v02/policy.pt --train-data data/evidence/train --val-data data/evidence/dev \
  --steps 1000 --check-only --out runs/evidence-check
```

For a matched B3 comparison, train the two arms on identical oracle READ trajectories with matched exposure and tuning budget. Keep the original 0.2 initialization for its arm. Monitor no-tool speech across adaptations. Use the trained checkpoints to render the panel below before learned B4 tool selection.

## Compare what the two voices say

The panel includes three fixed 24 kHz synthetic spoken prompts, each with an original fact, a swapped fact and a withheld READ. It covers a Friday exception, a paraphrase and a transposed access code. The report records input hashes, visibility times, deadlines, the checkpoint architecture and the Git commit of the imported model when run from a checkout. SEARCH and READ are supplied through the validated runtime. Earlier audio uses generated assistant feedback. Reported delay runs from backend result arrival to the first audio tick that actually acquires its working bank. It includes tick scheduling. [Panel and expected facts](../datasets/evidence-panel/panel.json) · [Replay code](../evals/evidence_panel.py)

From the repository root, use one environment with both releases' dependencies. Create the sibling GRU worktree once at the last revision that changed the 0.2 implementation. Both arms use the current panel and the same device. Set each checkpoint path to its trained arm.

```bash
git worktree add --detach ../fluffy-gru 5e54b47
FLUFFY_PANEL_LEGACY=1 PYTHONPATH=../fluffy-gru/src/fluffy/0.2 python -m evals.evidence_panel --checkpoint /path/to/v02-evidence.pt --device cuda --paced --out runs/panel02
python -m evals.evidence_panel --checkpoint /path/to/v03-evidence.pt --device cuda --paced --out runs/panel03
python evals/score_evidence.py runs/panel03/report.json runs/panel03/reviews.json
```

Give blinded listeners the spoken question and the generated clip with a masked arm label. Keep expected facts and passages with the scorer. Record the fact actually heard under each clip filename, e.g. `{"clip-00.wav":"eleven"}`; enter a canonical identifier preserving order and case. Use `<abstain>` for an explicit lack-of-evidence response and `<unintelligible>` for silence or unintelligible output. Score both arms, including withheld controls. Record the number correct per condition and the publication latency distribution. The nine clips are a diagnostic. Reserve unseen speakers, documents and question families for a larger confirmation panel.

The reported wiring run used the original prompt WAVs from `fa94b07`. The regenerated references include a one-second silent tail, which moves the scheduled READ later in replay. The local zero-update wiring run used identical random speech weights and eight output ticks after each prompt. All nine paired clips matched sample-for-sample before READ arrival or throughout the withheld control. Median result-to-visible time across six positive READs was 80.0 ms for 0.2 and 79.8 ms for 0.3 on CPU. These small, tick-quantized samples measure visibility in the loop. Trained answer accuracy and accelerator timing remain open. [Diagnostic results](../evals/evidence-01/panel-smoke.json)
