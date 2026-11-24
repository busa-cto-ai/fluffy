# Matched color swap after the live miss

Use the operator’s exact wording, “My chosen color is red. Which color did I choose?”, and replace red with blue. FFmpeg Flite renders the common prefix, each color, and the common question separately in its rms voice. The runner places both colors in an equal-length slot. Prefix, suffix and total duration must match sample for sample outside that slot. These synthetic prompts approximate the words of the live trial. Its microphone waveform, session history and prompt timing were unavailable.

Replay each prompt at tick 0 and tick 40 in fresh sessions with 135 input ticks. Reset the sampler to the same seed for each color and each model. Each onset retains the same batch position across the swap. The frozen release and saved B1 adapter see the same streams. Both generate their own text and audio. There is no training.

Score independently transcribed assistant audio. A correct answer identifies the stated color as the user's choice after it was spoken. An unrelated mention, an unclear word, a question asking for the missing color, or two conflicting answers earn no credit. A pair passes only if changing the input from red to blue changes the answer in the corresponding direction. Report each onset separately.

Run from the repository root with the saved generated-history adapter from B1. The first command writes a fresh run directory. Substitute that path in the second command to transcribe the saved synthetic responses.

```bash
NO_TORCH_COMPILE=1 uv run --with moshi==0.2.13 python -m experiments.phase_b.color_swap.code.run
uv run --env-file .env --with openai==3.6.0 python -m experiments.phase_b.voice_adaptation.code.transcribe RUN_DIRECTORY
```
