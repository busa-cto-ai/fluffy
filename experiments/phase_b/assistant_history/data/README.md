# Assistant history and question timing

The split fixes two colors, two training voices and two fresh evaluation voices. Each voice reads both colors. Each recording is replayed once at tick zero and once after 40 ticks of silence (3.2 s). These are scheduled offsets relative to session start. Actual greeting timing is model-generated.

Training uses FFmpeg Flite with a synthetic slt reply. The recorded-history control hears silence on the assistant track before that reply. The generated-history adapter hears the frozen model's own audio codes and aligned text up to the first audible reply tick. From that tick onward both adapters train on the same recorded answer and the same text targets. Both fit only the red and blue rows of the text output head. All arms receive identical test inputs, use the same seed and generate their own text and speech throughout evaluation.

The four evaluation WAVs were rendered with OpenAI TTS using the manifest. Reuse the saved files to preserve the exact audio. The two voices and two prompt templates were held out of all B1 training. Each run includes 135 input ticks (10.8 s). The assistant hears only the user waveform.

Score the saved assistant audio by independent transcription. Give one point for an unambiguous requested color after the user has said the color. Mark an unclear or apparently anticipatory answer for timing or listening review. A single repeated color can earn at most half credit. Report the results per onset and per word. For a candidate live trial, require gains over both controls, a correct answer for each color, and complete decoded frame counts. Human listening and live timing remain separate checks.
