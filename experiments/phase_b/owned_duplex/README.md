# Project-owned duplex speech and evidence pilot

Open [the local microphone UI](http://localhost:9000), use headphones, and say **Alpha**. While the answer is audible, say **Bravo**. Alpha queries shipment A148 (09:15). Bravo switches to A184 (14:30). The first-party model runs on CPU with no Moshi weights, Mimi, hosted ASR or inference API. Human microphone performance on this model still needs evaluation.

## What runs on each clock

| Path | Implementation |
| --- | --- |
| Audio in and speech state | The browser captures and plays continuously at 24 kHz. Every 40 ms, short spectra and the previous emitted acoustic unit enter a two-layer, four-head causal PyTorch Transformer. It recomputes a bounded 36-frame history. |
| Output and interruption | A learned autoregressive head chooses the next 40 ms unit from a bank of 112 PCM frames, including silence. The two training answers use one synthetic voice. On new speech, a level detector advances the epoch, invalidates old evidence and fades the current output to zero over 5 ms. The browser clears queued output from the obsolete epoch. The acoustic cutoff and epoch change are runtime rules. |
| Action gate and query | A learned gate can launch a lookup from a detached state snapshot. In a background worker a GRU decoder emits an operation, argument and end token under a finite grammar. For this fixture the operation order is fixed. The learned choice is which shipment to search. Only source IDs returned by that search are legal for the following read. |
| Runtime and memory | The existing read-only runtime validates typed `SEARCH` and `READ` calls. At most two jobs run per session. Requests carry a correlation ID and epoch. A GRU encodes each accepted text record. Memory holds at most two records of 24 tokens each, scoped by source, version, epoch and a ten-second expiry. Late obsolete results are dropped. |
| Evidence to speech | The temporal state queries the memory via four-head cross-attention with a learned sigmoid gate. The speech head uses this evidence-conditioned state. The action gate and its decoder use the pre-read state in this pilot. Audio decoding continues every tick, including when memory is empty or a tool is delayed. Direct injection and tool results use the same text encoder. |

This is a closed-vocabulary architecture demonstration. The waveform bank contains the two trained answer sentences, split into individual frames. It can test which fact is spoken, when speech stops and how retrieval overlaps audio. Conversational language generation, open arguments, an expandable audio codec and an acoustically measured speaker stop time remain future work. [Model](code/model.py) · [Session runtime](code/session.py)

## Run and reproduce

Use Python with PyTorch, NumPy and aiohttp. Training and replay also use FFmpeg with Flite. The four local Flite training voices and archived synthetic WAVs provide the input commands. Nova and echo contribute training recordings. Alloy is reserved for this replay. OpenAI TTS was used once to create those WAVs. Training draws the evidence time independently of the acoustic state, including examples with no evidence. [Curriculum](data/curriculum.json) · [Training loop](code/train.py)

Run these from the repository root. The training command creates a new checkpoint directory. Pass its `policy.pt` to replay or serve when using a fresh run. The defaults load the recorded candidate.

```bash
python -m experiments.phase_b.owned_duplex.code.train
python -m experiments.phase_b.owned_duplex.code.replay
python -m experiments.phase_b.owned_duplex.code.serve --port 9000
python -m experiments.phase_b.owned_duplex.code.probe --port 9000
```

## Recorded evidence

- The first three-voice fit cut the answer on interruption but missed the Bravo lookup. The second fit used six voices and examples containing an earlier utterance in the attention window. It has 122,472 trained parameters. [First replay](results/first-replay/report.json) · [Candidate training](results/voice-policy/training.json)
- On paced synthetic speech, the candidate interrupted one active answer, ran a fresh search/read and spoke the corrected time. In a separate run the old search finished after the new evidence arrived and was rejected. All six trials processed 145 input and 145 output frames within the 40 ms submission budget in this run. [Replay traces](results/voice-replay/report.json)
- With identical input PCM, injecting 09:15 or 14:30 yielded the corresponding spoken phrase frame for frame. Withholding the record yielded silence. **Five of six scenarios passed.** A held-out “hello” incorrectly triggered a lookup and spoken answer. Tool gate specificity remains an open problem. [Evidence-swap and negative controls](results/voice-replay/report.json)
- The paced browser socket returned all 145 output frames, including a cutoff on the first correction frame and the full corrected answer. From the scheduled start of the capture frame to receipt of its fade at the client was 46.54 ms. Speaker-device buffering adds latency. [Endpoint probe](results/browser-endpoint-01/report.json)
- In headless Chromium with a synthetic microphone, the initial run stopped playback but queried Alpha twice. We disabled automatic gain and noise suppression in the microphone request while retaining echo cancellation. The subsequent run streamed 174 consecutive frames, cut playback and read A184 after A148. These two runs do not establish which browser setting caused the first error. [Initial browser run](results/browser-client-01/report.json) · [Subsequent run](results/browser-client-02/report.json)

A repeat of the Chromium trial delivered 174 consecutive responses, interrupted playback and accepted A148 followed by A184. With Playwright and Chromium installed, run `node experiments/phase_b/owned_duplex/code/browser_probe.cjs INTERRUPT_USER_WAV NEW_RUN_DIRECTORY` against the running service. [Repeat browser run](results/browser-client-03/report.json)
