# Spoken color repetition

The split fixes prompts, speakers and answer words before training. Each template appears with both answers. The eight training pairs use kal and slt for the user and slt for the reply. The four evaluation prompts use unseen templates and two other Flite voices, awb and rms. The answer vocabulary stays fixed at “red” and “blue.” All audio is synthesized locally at 24 kHz. Phase A panel prompts stay outside training.

Training uses separate user and assistant Mimi streams on the 80 ms clock. The reply starts two frames after the user clip ends (rounded up). Its first frame with a PCM16 peak of at least 128 supplies the aligned word label. Other assistant text ticks use the checkpoint’s padding token. A linear weight update changes the red, blue and padding rows of the text output head. The fixed-padding follow-up trains only the two answer rows. All vocabulary logits still compete and the depth model generates audio normally.

Both evaluation arms receive the same eight-second user track per case. The prompt starts at tick zero and is followed by silence, so the model can greet the user during the question. The assistant generates its own text and audio throughout. The runner resets the random seed and streaming state between arms. It uses a 160-frame attention window, longer than every example, to limit CPU cache memory.

## Scoring

Credit a reply that states the requested color unambiguously. Mark silence, a wrong color, or an unresolved choice as a miss. Listen to ambiguous transcriptions before assigning credit, or record them as uncertain. Report scores by word as well as overall to expose constant-answer behavior. Independent ASR hears only the generated assistant waveform. Native model text is a diagnostic. Decoded frame counts measure continuity in offline replay. Live packet loss, barge-in timing and human-rated intelligibility need separate measurements.
