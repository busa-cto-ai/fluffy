# Composing spoken departure times

Open [localhost:9001](http://localhost:9001) with headphones. Say **Alpha** for **09:45**, then say **Bravo** while Alpha’s answer is playing for **14:15**. The same project-owned checkpoint serves both answers on CPU. The original two-phrase service uses port 9000. [Live document pack](data/demo-pack.json)

## What changed

The decoder learns individual 40 ms units from one shared prefix (“The departure time is”), three hours and three minute values. The training set contains six complete times. All hour endings provide the same cue to begin speaking the minute. A query derived from the previous speech unit and the causal state reads hour/minute embeddings through gated cross-attention. The output head chooses each successive audio frame. An explicit parser extracts one supported HH:MM value from a validated evidence record. This pilot supports nine time combinations and one synthetic output voice. [Model](code/model.py) · [Training and held-out combinations](data/split.json)

The checkpoint reuses the original temporal core, tool gate and constrained query decoder. An utterance classifier verifies a proposed lookup from the acoustic frames since speech onset. A second variant checks how similar those frames are to positive and negative training recordings. Its threshold was calibrated by excluding each training speaker and, for negatives, the word itself from the reference set. Alloy “hello” was a known regression. Shimmer was used for diagnosis before calibration. Fable was reserved for confirmation. [Calibration procedure](code/calibrate.py) · [Voice and word split](data/gate_panel.json)

## Results

| Across three synthetic voices | Correct shipment on six commands | False lookups on twelve non-commands |
| --- | ---: | ---: |
| Original owned model | 6/6 | 6/12 |
| Utterance verifier | 5/6 | 3/12 |
| Verifier with reference recordings (port 9001) | 5/6 | 2/12 |

The calibrated model ignored “hello” on all three voices. Shimmer’s “weather” and “purple” still triggered lookups, and Fable’s “Bravo” was missed. The stricter check suppressed one further erroneous lookup on Fable’s “morning.” Keep the previous checkpoint as a control for the loss in command recall. [Verifier comparison](results/verifier-confirmation/report.json) · [Calibrated comparison](results/confirmation-01/report.json)

- **Compositional speech.** Holding the Alpha recording fixed and changing only the retrieved record produced the exact intended frames for all nine times. Three complete hour/minute pairs were excluded from training. Independent ASR recovered “nine forty-five,” “twelve thirty” and “fourteen fifteen” from the saved replies. Its input was only the assistant waveform. The unsupported 18:55 record yielded silence. [Frame scores](results/confirmation-01/report.json) · [Transcriptions](results/panel-01/transcripts.json)
- **Duplex and tools.** All six paced replay scenarios passed, including stale-result rejection, withheld evidence and the previous “hello” failure. In the separate alternate-pack WebSocket trial, the client received 145 consecutive frames, a fade on the first correction frame and the full 14:15 waveform. The fade reached the client 43.98 ms after the start of that synthetic capture frame. [Replay](results/duplex-calibrated/report.json) · [Endpoint](results/live-endpoint/report.json)
- **Browser.** Chromium streamed 167 consecutive frames with a fake microphone, interrupted playback, and displayed A148 at 09:45 followed by A184 at 14:15. Human microphone and speaker testing remains open. [Browser report](results/browser-01/report.json)

## Reproduce

Use the development environment for the owned pilot (PyTorch, NumPy, aiohttp and FFmpeg with Flite). The evaluation WAVs are included. OpenAI TTS created the fresh synthetic inputs and independent ASR scored three outputs. Both services are outside training and live inference. Run from the repository root. Training requires the previous owned checkpoint at its recorded path. Training, calibration and evaluation accept `--out` for a new results directory.

```bash
python -m experiments.phase_b.composed_times.code.train
python -m experiments.phase_b.composed_times.code.calibrate TRAIN_RUN/policy.pt
python -m experiments.phase_b.composed_times.code.evaluate CALIBRATION_RUN/policy.pt --confirm
python -m experiments.phase_b.owned_duplex.code.replay --checkpoint CALIBRATION_RUN/policy.pt
python -m experiments.phase_b.owned_duplex.code.serve --checkpoint CALIBRATION_RUN/policy.pt --pack experiments/phase_b/composed_times/data/demo-pack.json --port 9001
python -m experiments.phase_b.owned_duplex.code.probe --checkpoint CALIBRATION_RUN/policy.pt --port 9001 --expected-time 14:15
```
