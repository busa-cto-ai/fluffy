# Paired one-word replies

The user says “Please say red” or “Please say blue” in FFmpeg Flite's kal voice. The assistant says the requested word in the slt voice. All four files are synthetic mono 24 kHz PCM16. These diagnostic examples are separate from the four Phase A evaluation prompts.

To regenerate an utterance, run this command from this directory with the corresponding text, voice and filename.

```bash
ffmpeg -f lavfi -i 'flite=text=Please say red.:voice=kal' -ar 24000 -ac 1 -c:a pcm_s16le user-red.wav
```

The runner places the user and assistant on separate tracks, rounds the end of the user clip up to a Mimi tick, then adds two silent ticks before the assistant clip. It encodes each track with fresh streaming state. An assistant frame scores if its peak absolute PCM16 amplitude reaches 128. The first such frame supplies an approximate word onset.

Across three passes, only the assistant text ID at that onset changes. The experiment supplies the matching word, the other word, or the checkpoint's padding ID. The frozen model sees the same past audio codes each time. The score is mean negative log likelihood in nats for the recorded first assistant codebook on active frames. Lower values mean the model assigned greater probability to the recorded targets. Free-running spoken answers are evaluated separately.
