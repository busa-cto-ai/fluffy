# Hearing a shipment request in context

**Operator panel.** Open [localhost:9002](http://localhost:9002), click **Start panel**, and read the seven prompts in your normal voice. Record and score each prompt separately. The original owned model and the calibrated time model receive identical PCM in fresh sessions. Scoring runs locally after capture. The browser and server discard the audio after scoring. **View report** shows the saved actions and scores. The regular duplex conversation remains available on [port 9001](http://localhost:9001).

## Matched speech replay

Two synthetic voices (Onyx and Fable) supplied 26 trials. Fable appeared in an earlier evaluation; neither voice was used to train the calibrated gate. The four full-sentence requests and four incidental mentions are complete TTS recordings. A second set changes only a spoken prefix while keeping the shipment name, acoustic suffix, sample offset and total duration fixed. The background conditions use the other voice speaking about an open window, either alone or mixed with a foreground keyword at +6 dB RMS over the keyword interval. These mixtures model one form of interference. [Prompts](data/panel.json) · [Panel implementation](code/panel.py)

A request passes if exactly one lookup returns the expected source and the model emits its complete answer in order. For synthetic inputs with a known keyword onset, an earlier dispatch fails. Abstention requires both zero lookups and silent output. The fixture uses 09:15 and 14:30 so both checkpoints can speak both answers. The separate paced regression passed all six existing interruption, grounding, stale-result and silence scenarios. [Duplex control](results/duplex-control/report.json)

| Condition | Original correct | Calibrated correct |
| --- | ---: | ---: |
| Isolated keyword | 3/4 | 3/4 |
| Full-sentence request | 2/4 | 0/4 |
| Full-sentence incidental mention | 1/4 | 3/4 |
| Matched request prefix | 3/4 | 0/4 |
| Matched mention prefix | 0/4 | 4/4 |
| Background speech alone | 1/2 | 1/2 |
| Foreground keyword over another speaker | 1/4 | 1/4 |

Neither model handled both members of any matched request/mention pair correctly. Two ticks after each input ended, the temporal state and acoustic verifier input were byte-identical across the two intents within each model. The common endings lasted 1.95–2.40 seconds; the core sees a 1.44-second window. At that decision point a threshold change cannot recover the earlier wording in these trials. [Scores and state hashes](results/context-trace/report.json)

## Bounded intent memory probe

We kept the calibrated temporal core frozen and accumulated a running mean of its states on voiced ticks (48 floats and a count, reset per clip). This diagnostic uses silent assistant history and a known utterance boundary. A two-centroid readout was fitted on one voice and one shipment's prefix pair, then tested on the other voice and shipment. The four folds reuse two voices and two shipments. [Probe code](code/retention.py)

The final rolling state classified both members correctly in 0/4 matched pairs. The running mean did so in 3/4, and in 2/4 pairs of separately worded intact sentences. The result motivates training a bounded utterance-level state on more speakers and request/mention contrasts. The live gate still uses its existing state. [Per-fold results](results/retention-01/report.json)

## Reproduce

Use the owned pilot’s PyTorch, NumPy and aiohttp environment. Synthetic inputs are included. OpenAI TTS was used to render them once. The evaluation path only uses local checkpoints.

```bash
python -m experiments.phase_b.request_context.code.panel
python -m experiments.phase_b.request_context.code.retention
python -m experiments.phase_b.request_context.code.listen --port 9002
```

Operator scores are saved under `results/operator-<session>/report.json`. Each clip is capped at eight seconds. Partial reports identify how many prompts have been scored. A Chromium fake-microphone run on a separate instance exercised all seven prompts, including silence and duplicate checks. It measures the UI and scoring path; human performance requires an operator trial. [Browser verification](results/browser-01/report.json)
