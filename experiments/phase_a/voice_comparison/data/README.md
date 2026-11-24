# Four spoken prompts

The [case manifest](cases.json) fixes the words, task family and expected answer before inference. Each mono PCM16 WAV contains three seconds of silence and one English question at 24 kHz, synthesized with FFmpeg Flite's SLT voice. The silent lead-in lets a duplex model greet the speaker. Moshiko's endpoint probe also adds its established one-second lead-in and eight seconds of listening time after the clip. Each case starts a new conversation.

The two animal questions change one word and swap the correct answer. The room pair uses the same two room numbers in opposite order. Credit a response that clearly identifies the correct animal or final room. Allow number words, digits and explanations. Mark unresolved ambiguity, silence, irrelevant speech and the superseded room as misses. Mark unintelligible or uncertain output separately for listening review.

Use an independent transcription of the generated WAV for scoring. Retain the native model text and cascade ASR for diagnosis. The ASR evaluator receives only assistant audio. The prompts exercise a correction within one user utterance. A separate B2 trial interrupts active assistant speech.
