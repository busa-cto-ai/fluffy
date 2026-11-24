# Training with the assistant’s own speech history

The generated-history adapter spoke the requested color clearly enough for independent transcription in **5/8** replays. The recorded-history adapter scored **2/8** and frozen Moshiko **1/8**. Both adapters trained the same 8,192 output weights on eight examples. Only the assistant’s text and audio history before the supervised answer changed. All eight generated training prefixes contained non-padding text. [Split and scoring rule](../../data/README.md) · [Configuration, fit losses and token timestamps](report.json)

| Held-out voice, word and prompt start | Frozen | Recorded history | Generated history |
| --- | --- | --- | --- |
| nova, red, 0 s | Greeting | Greeting | Greeting |
| nova, red, 3.2 s | Acknowledgment | Acknowledgment | [Red ✓](generated/nova-red-40/audio_transcription.json) |
| nova, blue, 0 s | Greeting | Greeting | [Uncertain, “clue”](generated/nova-blue-0/audio_transcription.json) |
| nova, blue, 3.2 s | “You are welcome” | Asked for the word | Asked for the word |
| echo, red, 0 s | [Red ✓](frozen/echo-red-0/audio_transcription.json) | [Red ✓](recorded/echo-red-0/audio_transcription.json) | [Red ✓](generated/echo-red-0/audio_transcription.json) |
| echo, red, 3.2 s | Apology | Apology | [“Oh, red?” ✓](generated/echo-red-40/audio_transcription.json) |
| echo, blue, 0 s | [Uncertain, “Boo”](frozen/echo-blue-0/audio_transcription.json) | Same waveform | [“You chose blue” ✓](generated/echo-blue-0/audio_transcription.json) |
| echo, blue, 3.2 s | Disputed the premise | [Blue ✓](recorded/echo-blue-40/audio_transcription.json) | [Blue ✓](generated/echo-blue-40/audio_transcription.json) |
| **Immediate / delayed (each out of 4)** | **1 / 0** | **1 / 1** | **2 / 3** |
| **Red / blue (each out of 4)** | **1 / 0** | **1 / 1** | **3 / 2** |

The scoring rule credits an unambiguous single color, including tentative delivery or a rambling continuation. Three of the generated-history successes had such qualifications. The frozen and recorded arms have one uncertain case each with identical audio. A second recognizer omitted the disputed phrase. The generated arm has one different uncertain case. All totals exclude uncertain cases. [Second transcription](frozen/echo-blue-0/audio_review.json)

All 24 replays decoded the expected 134 frames (10.72 s) from 135 input ticks, including the model’s one-tick delay. Six of eight generated-history waveforms differed from the frozen control, compared with two of eight in the recorded-history arm. Every system heard the same four source recordings, each played at two offsets. One sampling seed, paired voices/templates and a two-word vocabulary limit the result to this panel. The candidate qualifies for a live microphone trial.

The saved adapter also passed a paced GPU trial through the microphone UI’s WebSocket on localhost port 8999. It returned 11.84 s of audio during an 11.98 s input stream. The model’s internal text included “Red is a primary color.” In the subsequent operator microphone test, the red question drew an unrelated recommendation for Python. The candidate server’s output log corroborated the topic. [Live observation](../operator-mic-01/report.json) [Adapted GPU endpoint report](../live-endpoint-01/report.json)
