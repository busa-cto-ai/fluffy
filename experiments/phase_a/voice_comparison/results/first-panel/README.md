# Spoken comprehension and self-correction

One fresh session per case per system, using the [fixed input set and scoring rule](../../data/README.md). Each cell links to an independent ASR transcription of the assistant audio. The input clip's PCM hash matched across all three systems for each case.

| Prompt | OpenAI cascade | OpenAI Realtime mini | Local Moshiko |
| --- | --- | --- | --- |
| Which animal barks? | [Dog ✓](cascade/animal-barks/audio_transcription.json) | [Dog ✓](realtime/animal-barks/audio_transcription.json) | [Discussed mammals](moshiko/animal-barks/audio_transcription.json) |
| Which animal meows? | [Cat ✓](cascade/animal-meows/audio_transcription.json) | [Cat ✓](realtime/animal-meows/audio_transcription.json) | [Dingo](moshiko/animal-meows/audio_transcription.json) |
| Room six, corrected to nine | [Nine ✓](cascade/room-nine/audio_transcription.json) | [Speculated that the box moved](realtime/room-nine/audio_transcription.json) | [Offered to find information](moshiko/room-nine/audio_transcription.json) |
| Room nine, corrected to six | [Six ✓](cascade/room-six/audio_transcription.json) | [Asked for confirmation](realtime/room-six/audio_transcription.json) | [Six ✓](moshiko/room-six/audio_transcription.json) |
| **Directly correct** | **4/4** | **2/4** | **1/4** |

Median time from completed input to first returned PCM was 3.61 s for the cascade and 0.89 s for Realtime. Realtime received paced speech with a manual end signal. Moshiko returned audio during input on all four runs. Its first decoded frame can contain silence or a greeting, so measuring answer latency requires identifying the start of a relevant spoken answer.

These are single trials with one synthetic user voice. The room prompts test a correction within one user utterance. Interruption during assistant speech has a separate B2 trial planned.
