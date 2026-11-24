# Streaming utterance memory for tool requests

The speech pilot sees 1.44 seconds of recent audio. A request and an incidental mention can end with several seconds of identical speech. This experiment trains a bounded memory to retain cues from the opening words and supply a shipment ID to the asynchronous query decoder.

## What runs per audio tick

Two causal convolutions encode the most recent eight 40 ms frames. A running elementwise maximum over voiced ticks retains 48 floats per session. Each new tool decision uses two learned heads to detect a request and the presence of a shipment name. A learned projection supplies the initial state of the existing constrained query decoder. It must still select an allowed ID, run validated `SEARCH` and `READ`, and wait for evidence before speaking.

The original gate handles utterances up to 24 ticks (960 ms). The longer path waits for five quiet ticks (200 ms). A gap of at least 12 ticks, an onset after a dispatch, or an interruption during output starts a fresh summary. A shorter pause within a pending request preserves the summary. The longer path reads the acoustic summary directly. The temporal Transformer and evidence cross-attention continue to drive speech output.

## Training and evaluation

Only the 44,181 new parameters are trained. The first fit uses local Flite voices, paired prefixes with identical endings, intact requests and mentions, incomplete requests, and unrelated speech. The second fit adds synthetic Nova and Echo recordings using the same optimizer, seed and 600 steps. The two fits share the calibrated speech checkpoint. [Local curriculum](data/curriculum.json) · [Synthetic voice split](data/voices.json)

The original Fable and Onyx panel exercises real session decisions. A request passes with exactly one timely dispatch, the correct source and the full expected spoken unit sequence. Mentions require silence and zero dispatches. The report includes isolated keywords, overlapping voices, paired prefix removal and eight complete phrases in a Flite voice excluded from memory training. Shimmer supplies eight additional confirmation sentences. Only training fixture creation uses TTS. All model inference and scoring run locally.

## Results and live trial

| Correct synthetic trials | Calibrated | Flite-only memory | Cross-voice memory |
| --- | ---: | ---: | ---: |
| Intact requests, Fable and Onyx | 0/4 | 1/4 | 4/4 |
| Intact mentions ignored | 3/4 | 4/4 | 3/4 |
| Both sides of matched prefix pairs correct | 0/4 | 1/4 | 3/4 |
| Keywords over another voice | 1/4 | 0/4 | 0/4 |
| New intact requests, AWB | 0/4 | 1/4 | 1/4 |

Erasing the prefix suppressed all four matched lookups with the cross-voice fit. On the separate Shimmer confirmation set, it answered 2/4 requests and ignored 3/4 mentions. Counts are small and the original panel informed the decision to add training voices. [First fit](results/panel-01/report.json) · [Final paired and confirmation scores](results/panel-final/report.json)

All six paced duplex scenarios passed, including stale-result rejection and swapped or withheld evidence. When a full sentence interrupted the very first assistant unit, the assistant faded on the first voiced input tick. The summary then matched a fresh session at every measured tick for both a Bravo request and a Bravo mention. All three withheld hour/minute combinations passed. The short-word panel still missed Fable’s Bravo and triggered on Shimmer’s “weather” and “purple.” [Paced trials](results/duplex-final/report.json) · [First-frame interruption](results/interrupt-on-first-frame/report.json) · [Time and gate controls](results/times-final/report.json)

A paced WebSocket replay used full sentences for both the first request and the interruption. The server returned all 239 frames. The client received the fade 45.73 ms after the start of the first correction frame and verified the complete 14:15 waveform. This timing ends at socket receipt, before speaker playback. [Sentence-level endpoint trace](results/sentence-socket/report.json)

Open the local UI and start the microphone. Ask “Could you check when shipment Alpha departs?” Once the assistant starts speaking, interrupt with “What time does shipment Bravo leave?” Listen for the interruption and the corrected time of 14:15. Alpha is scheduled for 09:45 in the demo pack. A synthetic Chromium microphone trial returned 173 consecutive frames and showed both evidence sources. Human results for this checkpoint are pending. [Live UI](http://localhost:9003) · [Browser trace](results/browser-01/report.json)

## Reproduce

Use the owned pilot's CPU PyTorch environment and FFmpeg with Flite. The synthetic WAVs are included. Run from the repository root with a fresh output directory for each command.

```bash
exp=experiments/phase_b/utterance_memory
mod=experiments.phase_b.utterance_memory.code
python -m "$mod.train" --cross-voice --out "$exp/results/my-fit"
ckpt="$exp/results/my-fit/policy.pt"
python -m "$mod.evaluate" "$ckpt" --confirm
python -m "$mod.correction" "$ckpt"
python -m experiments.phase_b.owned_duplex.code.replay --checkpoint "$ckpt" --out "$exp/results/my-duplex"
python -m experiments.phase_b.composed_times.code.evaluate "$ckpt" --confirm --out "$exp/results/my-times"
```

Omit `--cross-voice` to reproduce the Flite-only fit. The time evaluator returns a nonzero exit status if any command or abstention case fails. Its report includes all outcomes.

To serve the saved cross-voice checkpoint locally, run the following command from the repository root.

```bash
python -m experiments.phase_b.owned_duplex.code.serve \
  --checkpoint experiments/phase_b/utterance_memory/results/fit-cross-voice/policy.pt \
  --pack experiments/phase_b/composed_times/data/demo-pack.json --port 9003
```
