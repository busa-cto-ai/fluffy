# Experiment index

Each implemented experiment owns a directory under its phase. `code/` contains its entry point, `data/` describes or contains inputs, and `results/<run>/` contains one execution. Phase B follows the same layout. The project-level decisions and success criteria live in [plan.md](../plan.md).

The first scaling study targets one receptionist role. Its protocol records the data still needed and the held-out behaviors to score against the B4 release. [Receptionist study](scaling/receptionist/README.md)

| Phase A experiment | Question | Input and recorded outcome |
| --- | --- | --- |
| [Audio transport](phase_a/audio_transport/code/run.py) | Can capture continue during playback? | [Input notes](phase_a/audio_transport/data/README.md) · [Live WSL trace summary](phase_a/audio_transport/results/live-01/report.json) · [Replay after queue change](phase_a/audio_transport/results/wsl-burst-replay-01/report.json). The 500-block replay preserved samples. Capture-to-submission delay still peaked at 1.61 s. |
| [Frozen Mimi](phase_a/mimi_codec/code/run.py) | What does the codec alone cost? | [Offline CPU](phase_a/mimi_codec/results/mimi-01/report.json) exceeded 80 ms on 36 of 125 frames. The paced transport trials at [160 ms](phase_a/audio_transport/results/paced-mimi-bf16-01/report.json) and [320 ms](phase_a/audio_transport/results/mimi-320-verified/report.json) used CPU BF16 and 12 threads. At 320 ms all 226 blocks arrived for playback. |
| [OpenAI cascade](phase_a/openai_cascade/code/run.py) | Can a serial ASR, LLM and TTS pipeline answer the corrected code? | [Synthetic input](phase_a/openai_cascade/data/correction.wav) · [Report](phase_a/openai_cascade/results/openai-permission-retry-01/report.json). Correct reply, 10.59 s from completed input to first returned PCM. |
| [OpenAI Realtime](phase_a/openai_realtime/code/run.py) | How does a hosted speech model handle that same request? | [Input provenance](phase_a/openai_realtime/data/README.md) · [Report](phase_a/openai_realtime/results/native-reference-01/report.json). Correct reply, 0.79 s. Audio was sent during the utterance with a manual end signal. Both hosted times are single observations. |
| [Read-only tool replay](phase_a/tool_replay/code/run.py) | Can the runtime ignore obsolete evidence? | [Versioned logistics pack](phase_a/tool_replay/data/logistics-v1.json) · [Result trace](phase_a/tool_replay/results/correction-01/report.json). The accepted record belongs to A184, even when A148’s result arrives later. |
| [Local Moshiko reference](phase_a/moshiko_reference/code/serve.py) | Can the released dialogue model listen and speak continuously on the target GPU? | [Input and weights](phase_a/moshiko_reference/data/README.md) · [Endpoint probe](phase_a/moshiko_reference/code/probe.py). [First duplex trial](phase_a/moshiko_reference/results/first-duplex-trial/report.json) on the RTX 5090 Laptop GPU returned 13.44 s of audio while receiving input. The model greeted the speaker and missed the corrected code. The [operator live trial](phase_a/moshiko_reference/results/operator-live-01/report.json) passed. |
| [Spoken comprehension and correction](phase_a/voice_comparison/code/run.py) | Do matched spoken questions yield a direct answer and the corrected value? | [Four cases](phase_a/voice_comparison/data/cases.json) · [Three-system results](phase_a/voice_comparison/results/first-panel/README.md). Direct answers scored 4/4 for the cascade, 2/4 for Realtime mini and 1/4 for Moshiko. |

| Phase B experiment | Question | Inputs and results |
| --- | --- | --- |
| [B4 autonomous handbook retrieval](phase_b/b4_retrieval/README.md) | Can spoken questions drive SEARCH and a source-bound READ during duplex conversation? | Matched rank, preview and body swaps, archived and missing sources, no-lookup turns, follow-up and interrupted playback. |
| [B3 conversational evidence](phase_b/b3_evidence/README.md) | Does changing a supplied passage change the spoken answer while the microphone stays live? | Counterfactual answers, withheld and irrelevant notes, follow-ups, mid-speech revisions, and no-tool controls. |
| [B2 live streaming correction](phase_b/b2_duplex/README.md) | Can the reviewed speech head stop during audible output and speak the corrected color? | Human microphone trial, rendered audio, measured stop latency and held-out browser controls. |
| [Known content to speech](phase_b/content_speech/README.md) | Can an owned head speak held-out English phrases when given the words directly? | Single-voice training, free-running code generation, independent codec controls and blind listening. |
| [Remote policy reference](phase_b/remote_policy/README.md) | Can a shared causal policy learn from the information available during streamed speech and asynchronous tool execution? | [Preset](phase_b/remote_policy/data/pilot.json) · [Four wiring fixtures](phase_b/remote_policy/data/fixture/index.json) · [Five evaluation sessions](phase_b/remote_policy/data/heldout/index.json) · [Causality and two-source read](phase_b/remote_policy/results/source-keys-01/report.json) · [Paired evidence scores](phase_b/remote_policy/results/heldout-pair-01/report.json) |
| [Listening during spoken corrections](phase_b/correction_listener/README.md) | Can the listener act on a shipment correction and ignore an incidental mention during playback? | [Original missed gate](phase_b/correction_listener/results/baseline-trace/report.json) · [Confirmation and interruption tests](phase_b/correction_listener/results/panel-repair/report.json) · [Corrected reply](phase_b/correction_listener/results/shimmer-replay/corrected-reply.wav) |
| [Streaming neural speech synthesis](phase_b/neural_speech/README.md) | Can the owned speech policy synthesize an intelligible held-out reply and interrupt it during an asynchronous lookup? | [Blind transcripts](phase_b/neural_speech/results/times-01/transcripts.json) · [Unfamiliar requests](phase_b/neural_speech/results/unfamiliar-questions/report.json) · [Corrected speech](phase_b/neural_speech/results/followup-duplex/corrected-reply.wav) |
| [Trained utterance memory](phase_b/utterance_memory/README.md) | Can a streaming gate keep an earlier request cue and choose the right shipment after a long ending? | [Paired and confirmation panels](phase_b/utterance_memory/results/panel-final/report.json) · [First-frame interruptions](phase_b/utterance_memory/results/interrupt-on-first-frame/report.json) · [Browser microphone simulation](phase_b/utterance_memory/results/browser-01/report.json) |
| [Shipment requests, mentions and background speech](phase_b/request_context/README.md) | Does the gate retain the part of an utterance that makes it a request? | [Matched scores and state hashes](phase_b/request_context/results/context-trace/report.json) · [Bounded-memory probe](phase_b/request_context/results/retention-01/report.json) · [Human microphone panel](http://localhost:9002) |
| [Compositional time decoder and tool abstention](phase_b/composed_times/README.md) | Can it speak unseen hour/minute pairs and abstain on non-commands? | [Three-voice comparison](phase_b/composed_times/results/confirmation-01/report.json) · [Browser trial](phase_b/composed_times/results/browser-01/report.json) |
| [Project-owned duplex and grounded speech pilot](phase_b/owned_duplex/README.md) | Can an independent speech policy be interrupted while a delayed query and evidence update run? | [Training](phase_b/owned_duplex/results/voice-policy/training.json) · [Grounding and interruption](phase_b/owned_duplex/results/voice-replay/report.json) · [Browser microphone simulation](phase_b/owned_duplex/results/browser-client-02/report.json) |
| [Aligned assistant text](phase_b/text_conditioning/code/run.py) | How does supplying one aligned word change the probability assigned to recorded assistant speech? | [Paired fixtures and scoring](phase_b/text_conditioning/data/README.md) · [First pair](phase_b/text_conditioning/results/first-pair/report.json) |
| [No-tool voice adaptation](phase_b/voice_adaptation/code/run.py) | Does adapting the aligned text head improve generated speech on held-out prompts and speakers? | [Split and scoring](phase_b/voice_adaptation/data/README.md) · [First adapter run](phase_b/voice_adaptation/results/first-adapter/README.md) · [Fixed padding](phase_b/voice_adaptation/results/fixed-padding/README.md) |
| [Assistant speech history](phase_b/assistant_history/code/run.py) | Does hearing its own generated speech during training help the voice policy answer early or delayed prompts? | [Fixed split and scoring](phase_b/assistant_history/data/README.md) · [First panel](phase_b/assistant_history/results/first-panel/README.md) |
| [Matched spoken color swap](phase_b/color_swap/code/run.py) | Does changing only the spoken color change the answer after a live miss? | [Operator observation](phase_b/assistant_history/results/operator-mic-01/report.json) · [Inputs and pair scoring](phase_b/color_swap/data/README.md) |

## Running from the repository root

Run each experiment as a Python module from the repository root. Its implementation lives in its own `code/` directory. By default, each new run prints a unique path under its own `results/`. Use `--out` for a named, new directory. Models that download weights use the Hugging Face cache. Keep keys in the ignored root `.env`.

```bash
python3 -m experiments.phase_a.audio_transport.code.run replay
python3 -m experiments.phase_a.audio_transport.code.run live --seconds 10
python3 -m experiments.phase_a.tool_replay.code.run correction
uv run --with moshi==0.2.13 python -m experiments.phase_a.mimi_codec.code.run experiments/phase_a/openai_cascade/data/correction.wav
uv run --with moshi==0.2.13 python -m experiments.phase_a.audio_transport.code.run replay --mimi --cpu-bf16 --threads 12 --playout-ms 320 --wav experiments/phase_a/openai_cascade/data/correction.wav
uv run --env-file .env --with openai==3.6.0 python -m experiments.phase_a.openai_cascade.code.run
uv run --env-file .env --with 'websockets>=15,<17' python -m experiments.phase_a.openai_realtime.code.run experiments/phase_a/openai_cascade/data/correction.wav
```

The B1 conditioning experiment uses the same pinned Moshi package and checkpoint. Its CPU run uses BF16 dialogue weights and leaves the live GPU available. Run from the repository root.

```bash
NO_TORCH_COMPILE=1 uv run --with moshi==0.2.13 python -m experiments.phase_b.text_conditioning.code.run
```

To train the B1 color adapter and run both streaming replays, use the same Moshi environment and an FFmpeg build with the Flite filter. Substitute the new run directory in the optional OpenAI transcription command. Add `--freeze-padding` to the training command to reproduce the two-answer-row ablation.

```bash
NO_TORCH_COMPILE=1 uv run --with moshi==0.2.13 python -m experiments.phase_b.voice_adaptation.code.run
uv run --env-file .env --with openai==3.6.0 python -m experiments.phase_b.voice_adaptation.code.transcribe RUN_DIRECTORY
```

For the assistant-history comparison, the held-out input WAVs are included. Use the same B1 transcription command on the completed run to score all three arms.

```bash
NO_TORCH_COMPILE=1 uv run --with moshi==0.2.13 python -m experiments.phase_b.assistant_history.code.run
```

To serve the generated-history adapter on the local CUDA host, run the command below and open [localhost:8999](http://localhost:8999). The server uses the saved adapter and a 160-tick (12.8 s) temporal context. The startup log identifies the base revision and applied adapter hash.

```bash
uv run --with moshi==0.2.13 python -m experiments.phase_b.assistant_history.code.serve experiments/phase_b/assistant_history/results/first-panel/generated.pt
```

For WSL live audio, wear headphones and select a microphone using `pactl list short sources` and `--source NAME`. For a saved capture use `replay --wav FILE --timing TIMING_JSON` to preserve arrival jitter. For a CUDA codec run use `--device cuda` without CPU BF16. For the tool service use `serve` to accept JSON lines on stdin.

To run the local Moshiko browser reference on a CUDA host, start the following command, wait for the URL, then open [localhost:8998](http://localhost:8998) and enable the microphone. The first start downloads the BF16 weights. A second terminal can run the synthetic probe while the browser is disconnected. The server handles one conversation at a time.

```bash
uv run --with moshi==0.2.13 python -m experiments.phase_a.moshiko_reference.code.serve
uv run --with moshi==0.2.13 python -m experiments.phase_a.moshiko_reference.code.probe
```

## What belongs in a run

Keep inputs or their provenance in `data/`, record the model and conditions with each result, and link decision-making runs from this index. Reports are shareable after checking their contents. Place personal recordings in the ignored `data/local/` directory. Generated WAVs, tensor caches and detailed device timings stay local alongside their reports. Historical named runs retain their original reports. Small synthetic fixtures can be versioned so two systems hear identical audio.

For the comparison panel, use the corresponding baseline environment above and run `python -m experiments.phase_a.voice_comparison.code.run SYSTEM --out DIRECTORY` with `cascade`, `realtime` or `moshiko`. Use the same directory for all three. To independently transcribe the saved synthetic responses, repeat the command with `--transcribe` in an environment with the OpenAI SDK and key. Each system writes separate per-case results.
