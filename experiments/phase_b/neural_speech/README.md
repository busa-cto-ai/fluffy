# Synthesized speech on the owned duplex policy

The CPU checkpoint on port 9004 speaks “It leaves at” followed by a departure time. Every 40 ms it produces 960 new PCM samples. The checkpoint contains neural weights, phoneme schedules and timing metadata. Flite supplies training targets offline. OpenAI supplied synthetic test voices and blind transcriptions of generated answers. Inference runs entirely in local PyTorch. [Live microphone UI](http://localhost:9004)

## Architecture and training

The existing causal Transformer and evidence cross-attention choose the next speech unit. Each unit specifies four 10 ms positions in a phoneme schedule. The new acoustic head conditions on the current policy state, phoneme, neighboring phonemes and progress. It predicts quantized spectral envelope, energy, pitch and periodicity. A per-session source-filter synthesizer carries pitch phase and filter overlap between frames and resets on silence. A barge-in fades the last submitted sample and invalidates pending evidence as before. [Acoustic implementation](code/acoustic.py)

Training used 18 synchronized synthetic request/reply trajectories and three no-tool trajectories. Six distinct complete assistant replies supplied phoneme alignments and acoustic targets. We trained 65,955 acoustic parameters and updated the 19,140 parameters of the final speech-unit classifier. The input Transformer, tool path and evidence attention were frozen. The learned policies for choosing a prefix, hour and minute retain their fixed inventory and segment lengths. Open-vocabulary wording and learned duration control remain future work. [Curriculum](data/curriculum.json) · [Training report](results/fit-01/training.json)

## Results

| Trial | Observed outcome |
| --- | --- |
| Same input, changed evidence | All three withheld complete replies were intelligible to blind ASR, with times 09:45, 12:30 and 14:15. An unsupported time yielded silence. [Waveform transcripts](results/times-01/transcripts.json) · [Unit and evidence checks](results/times-01/report.json) |
| Six paced scenarios | Interruption, stale arrival, supplied evidence, swapped evidence, withheld evidence and no-tool speech all passed. Maximum measured processing time was 12.11 ms on the 40 ms clock. [Traces](results/duplex-01/report.json) |
| Unfamiliar wording | Both the recorded and synthesized checkpoints passed 4/8 requests, using the same eight clips. A pass requires one dispatch, the correct source and the expected speech-unit sequence. [Matched comparison](results/unfamiliar-questions/report.json) |
| Preselected live exchange | The first Onyx question triggered speech. The interruption stopped it on the first correction frame. The second wording yielded no new evidence or answer. All 285 frames returned. [Endpoint trace](results/unfamiliar-duplex/report.json) |
| Follow-up live exchange | We selected a Fable phrasing that passed for both shipments on the panel. The server returned 296/296 frames and the client received the fade after 44.23 ms from correction onset. Blind ASR heard “It was at 1415.” The time was correct and the prefix differed. [Trace](results/followup-duplex/report.json) · [Generated reply](results/followup-duplex/corrected-reply.wav) · [Transcript](results/followup-duplex/transcripts.json) |

Chromium with a synthetic microphone also observed both sources and 174 consecutive frames. Socket timing ends at client receipt. Human listening and physical playback latency remain unmeasured for this checkpoint. [Browser report](results/browser-01/report.json)

The first reported human Alpha/Bravo trial on port 9004 failed to produce a reply. The operator said both names repeatedly. At 29.4 s the browser showed 735 frames sent, 735 returned and zero with a nonzero output sample. The visible trace included input onsets and three pauses without a lookup. The supplied excerpt contains no dispatch or evidence. The exact gate check that rejected each attempt is unknown. A separate synthetic-browser replay of the recorded Onyx Bravo request also reached a pause without dispatch and returned 125 silent frames at the observation point.

## Live test and reproduction

Start the microphone and ask “Could you check what time shipment Alpha departs today?” Interrupt during the answer with the same question for Bravo. The demo pack gives Alpha 09:45 and Bravo 14:15. Listen for both the cut and the words after it.

From the repository root, use the owned pilot’s PyTorch, NumPy and aiohttp environment. Training additionally requires FFmpeg with Flite and the Flite SLT shared library. The unfamiliar-question recordings are included in `data/`. Each new run needs a fresh output directory.

```bash
exp=experiments/phase_b/neural_speech
mod=experiments.phase_b.neural_speech.code
python -m "$mod.train" --out "$exp/results/my-fit"
ckpt="$exp/results/my-fit/policy.pt"
python -m "$mod.listening" evaluate "$ckpt" --out "$exp/results/my-panel"
python -m experiments.phase_b.composed_times.code.evaluate "$ckpt" --confirm --out "$exp/results/my-times"
python -m experiments.phase_b.owned_duplex.code.replay --checkpoint "$ckpt" --out "$exp/results/my-duplex"
python -m experiments.phase_b.owned_duplex.code.serve --checkpoint "$ckpt" --pack experiments/phase_b/composed_times/data/demo-pack.json --port 9004
```

The time evaluator also runs the earlier keyword panel. It exits nonzero for the inherited misses on Fable’s Bravo and Shimmer’s “weather” and “purple.” The JSON records each result. To transcribe the synthetic held-out responses with the OpenAI SDK and a configured API key, run `python -m experiments.phase_b.neural_speech.code.transcribe "$exp/results/my-times"`.
