# B2 · Interruptible streaming speech

**The live trial passed.** The operator said “red,” heard “please find the …,” and interrupted with “blue.” They heard the first answer stop immediately and Fluffy say “Please find the blue light.” Local English Whisper independently transcribed the corrected browser playback exactly. [Listen to the rendered transition](data/listening/live-red-to-blue.wav) · [Operator report](results/operator-01/report.json)

| Physical microphone session | Result |
| --- | ---: |
| Continuous capture | 341 frames, 27.28 s at 24 kHz |
| Missing microphone samples / missed playout slots / late packets | 0 / 0 / 0 |
| Compute ticks over 80 ms | 0 |
| Red answer’s last audible sample after blue onset | 72.33 ms |

Latency starts at the first microphone sample above 128 PCM units in the detected onset frame and ends at the last old-response sample above that threshold on the browser render clock. The browser reported 41 ms of device output latency separately. The operator verified the acoustic result by ear. An earlier interruption in this session stopped output in 25.17 ms and the listener classified the next turn as “other,” so it produced no replacement on that turn.

## What ran live

| Component | Provenance and role |
| --- | --- |
| Input codec | Frozen pretrained Kyutai Mimi encodes each 80 ms microphone frame, including while Fluffy speaks. The listener receives reconstructed semantic and acoustic feature vectors from the eight codes. |
| Acoustic listener | Owned 156,899-parameter PyTorch GRU trained from scratch. On an utterance boundary it predicts red, blue or other from up to 75 ticks of causal acoustic history. |
| Turn handling | An RMS onset cancels the current response; four quiet ticks end the user turn. A confident color decision selects its word embedding in the fixed “please find the ___ light” scaffold. |
| Speech head | Owned 4,479,625-parameter model trained from scratch on 93 English SLT sentences in milestone 2. It predicts durations and all eight output codes, feeding back its previous generated codes. The frozen Mimi decoder renders the waveform. |
| Browser | One AudioWorklet captures while rendering. It assigns each response frame a capture-clock playout slot, counts missed slots and fades obsolete audio over 4 ms when the response changes. |

The two Fluffy modules contain 4,636,524 trainable parameters in total, fitted in separate stages. Input and output use independent streaming state with the same 79,308,609-parameter pretrained Mimi weights. [Codec checkpoint and parameter count](../../phase_a/mimi_codec/results/bf16-reference-01/report.json)

The live path operates directly on acoustic codes and content embeddings. The B1 88M temporal Transformer and evidence encoder are separate experiments. Flite supplies offline English training audio. Whisper only scores saved playback. This feasibility trial covers one referent, two colors and one English output voice. [Causal session](code/session.py) · [Listener](code/listener.py) · [Speech head](../../../src/synthesis.py) · [Worklet](code/audio.js)

## Experiments

The human-tested listener learned from 96 English recordings by kal, rms and slt, with eight timing, gain and noise variants per recording. It classified 9/9 isolated AWB recordings correctly on unseen scripts. The six-case browser panel tests both correction directions, repeating a color, an unrelated interruption, an uninterrupted answer and silence. It scores the audio returned by the browser render callback, continuity of capture, and a 160 ms render-stop budget. [Corpus](data/curriculum.json) · [Admission records](../../../datasets/review/b2-duplex.jsonl) · [First fit](results/listener-01/fit.json)

The first browser run missed six slots on its first answer. Warming the neural kernels before microphone capture removed the initial playout stall in the repeat. The repeat also exposed a startup capture-clock gap in the silence case. The UI now connects the graph while suspended and resumes once both routes are connected. The third run rendered all six cases without a missed slot, but “Thanks very much” triggered a red reply once. [First run](results/browser-01/report.json) · [Warm startup](results/browser-02/report.json) · [Graph startup and fade](results/browser-03/report.json)

A second fit used 216 English recordings, including more background phrases. On 64 continuous two-turn trials at different codec-frame alignments, **both fits passed 59/64**. The expanded fit fixed the alignment-sensitive “Thanks very much” case, missed one blue correction and still mistook “That will do” for blue. The expanded listener passed 9/10 browser scenarios, including all four additional cases. It abstained on the blue correction in one red-to-blue replay. Keep the first, human-tested listener as the B2 reference. [Ten-case replay](results/browser-04/report.json) · [Expanded corpus](data/expanded.json) · [Second fit](results/listener-02/fit.json) · [Alignment comparison](results/listener-02/alignments.json)

The final confirmation used the **same two checkpoints and endpoint as the human trial**. It passed all 10 scenarios and returned 953 consecutive microphone frames with zero late packets or missed playout slots. All seven interruptions occurred during audible output, with render-stop times of 39.62–105.12 ms. Local Whisper verified each expected final spoken answer. [Confirmation report](results/browser-confirmation/report.json)

## Reproduce

Use the B1 audio environment with the cached Mimi and Whisper small.en weights, FFmpeg with Flite, aiohttp, and Chromium with Playwright. Run from the repository root. The normal server binds to loopback and handles one microphone session at a time.

```bash
m=experiments.phase_b.b2_duplex.code
python -m "$m.data" work/b2-data
python -m "$m.fit" work/b2-data runs/b2-repro
python -m "$m.server" --listener runs/b2-repro/listener.pt --port 9016
```

Open [the live trial](http://localhost:9016). Say “red,” interrupt the audible answer with “blue,” then stop the microphone after the corrected answer finishes. The page displays the session ID. Its local directory under `runs/b2-live/` holds rendered assistant PCM, frame timing and model decisions. Microphone PCM is used in memory. Use the operator's stated colors to score the saved session.

```bash
ex=experiments/phase_b/b2_duplex/code
python -m "$m.operator" "runs/b2-live/$session" runs/b2-operator-repro --expected red blue
python -m "$m.panel" work/b2-data/test work/b2-panel-repro
node "$ex/browser.cjs" work/b2-panel-repro 9016
python -m "$m.score" work/b2-panel-repro runs/b2-live runs/b2-score-repro
node "$ex/test_worklet.cjs"
```

The locked speech weights are `runs/content-speech-connected-01/model.pt` and the live listener is `runs/b2-duplex-01/listener.pt`. For the second arm, pass `--expanded` to the data and panel builders and train from the resulting manifest. Generated weights, browser fixtures and individual session traces stay under ignored directories.
