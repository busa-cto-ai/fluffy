# B1 output · Known content to speech

The input is a sequence of English words or their learned content vectors. The output is 24 kHz mono PCM in the single SLT reference voice. The owned PyTorch head predicts duration and emits eight Mimi codes every 80 ms. Within each frame, a GRU conditions each codebook on the preceding choice. The next frame receives the model’s generated codes. The head and the conversational policy share the depth-decoding routine and train separate weights. The microphone, Whisper, and the Flite teacher are outside the inference path. [Synthesis API](../../../src/synthesis.py) · [Policy decoder](../../../src/model.py)

## Where phrase accuracy was lost

Three fits started from random weights with the same 128-dimensional head and 32-word vocabulary. All recovered every training word’s code sequence in free generation by update 200. The three development phrases contain nine words.

| Target preparation | Development word errors |
| --- | ---: |
| Isolated pronunciation with its original pauses | 2 |
| Word clipped from a running sentence | 5 |
| Isolated pronunciation trimmed using phone boundaries | 1 |

We selected the third fit before opening the eight-phrase test. Each row below uses the same written prompts and local greedy Whisper small.en. Digit and spelled-out number forms count as the same spoken word.

| Audio that Whisper heard | Exact phrases |
| --- | ---: |
| Continuous SLT teacher waveform | 8/8 |
| Same continuous waveform reconstructed by Mimi | 7/8 |
| Joined source-word waveforms | 6/8 |
| Joined source words passed through one continuous Mimi stream | 5/8 |
| Word-by-word Mimi reconstruction with a fresh codec state per word | 3/8 |
| Free-running Fluffy, decoded with the same resets | 3/8 |

Fluffy emitted every reference code on the test prompts. All eight generated transcripts matched the word-by-word Mimi controls. Giving that head more updates toward the same targets cannot recover the missing sounds. This panel measures the target construction and codec boundaries with one voice and one ASR scorer. It gives no model-size scaling curve. [Development runs](results/word-panel-01/development.json) · [Test audio scores](results/word-panel-01/test.json) · [Word controls](results/word-panel-01/word-controls.json) · [Continuous codec controls](results/word-panel-01/boundaries.json)

## Connected sentence training

The second experiment trains on naturally spoken, full SLT sentences. Each text vector receives the preceding and following word embeddings. Teacher phone boundaries supervise the duration of each word. At inference the duration head predicts those counts, and the decoder and Mimi keep state across the entire sentence. The dataset crosses four actions, four colors and four objects with an optional polite prefix. Both forms of each reserved combination are held out together. Three phrases used in the earlier diagnostic are excluded. The model supports new combinations of its 14 training words. Open-vocabulary synthesis remains a separate scaling question. [Frozen 93/16/16 split](data/connected/panel.json) · [Corpus recipe](code/sentences.py) · [Training](code/fit_connected.py)

### What changed with more updates or parameters?

Each arm saw the same 93 sentences, batch size of 160 ticks, seed 43 and optimizer settings. Evaluation used predicted durations, previous generated frames and local Whisper on the resulting WAVs. The 16 development phrases have 72 reference words. The 16 test phrases also have 72.

| Acoustic parameters | Updates | Exact development phrases | Development word errors | Exact test phrases | Test word errors |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,479,625 | 250 | 14/16 | 2 | 10/16 | 10 |
| 4,479,625 | 2,000 | 11/16 | 9 | 8/16 | 14 |
| 2,182,473 | 2,000 | 13/16 | 10 | — | — |

The full-length 4.48M arm was the initial test and supplies the blind recordings. The 250-step arm was a subsequent paired comparison on the same panel. It improved both transcript metrics. At equal updates the smaller model made fewer phrase-level failures and one more word error. A seed-43 sample of 16 **training** phrases from the full-length arm gave 7 exact transcripts and 18 errors in 73 words during free generation. A recording can be familiar and still go wrong during rollout. Continuous teacher controls scored 16/16 on both reserved splits.

Each split contains eight distinct action/color/object combinations, each with two prefix forms. The selection rule puts blue/yellow in development and red/green in test. All colors occur in training. Treat the results as a single-seed diagnostic for this grammar. The independent effects of corpus size, contextual conditioning and codec continuity have yet to be measured on the same phrase corpus. [Fits and transcripts](results/connected-01/) · [Blind listening clips](data/connected/listening/)

**Milestone 2 passed its feasibility check.** One blind listener transcribed B (“Find the red light”) exactly and judged both generated clips to sound like the SLT reference speaker. In A the listener heard “please new red boss” for “Please move the red box.” That gives one exact phrase out of two and three word edits across nine target words. Whisper transcribed both generated clips exactly. The listener heard “deep light blue” for the continuous teacher’s “Keep the light blue.” For the streaming handoff, the human-reviewed checkpoint is `runs/content-speech-connected-01/model.pt`. The 250-update checkpoint scored higher on the full Whisper panel and has no human listening result. [Blind listening record](results/connected-01/blind-listening.json)

For both blind clips, we passed detached checkpoint word embeddings directly to `pcm_chunks`, closed the stream after three frames, and replayed the phrase on the same codec instance. Both complete replays matched the published PCM byte for byte, including 500 ms of final silence. On the warmed RTX 5090 Laptop GPU, generating, decoding and copying each 80 ms frame to the CPU took a median 5.0 ms and a maximum 25.2 ms across 39 frames. This measures the synthesis call alone. Microphone capture and speaker playout deadlines belong to milestone 3.

## Run on the laptop

Use the B1 Python environment with the cached Mimi and Whisper small.en assets, FFmpeg with Flite, and the SLT library. The source manifests and WAVs regenerate under `work/`. Training rejects any waveform or manifest row whose checksum differs from its English single-voice review. Training checkpoints and scored waveforms go under `runs/`. Use fresh output directories for fitting and scoring.

```bash
module=experiments.phase_b.content_speech.code
panel=experiments/phase_b/content_speech/data/connected/panel.json
run=runs/content-speech-connected-repro
python -m "$module.sentences" work/content-speech-connected
python -m "$module.fit_connected" work/content-speech-connected "$run"
python -m "$module.score" "$run/model.pt" "$run/dev" --panel "$panel" --split development
python -m "$module.score" "$run/model.pt" "$run/test" --panel "$panel" --split test
python -m src.synthesis "$run/model.pt" "Please move the blue box" "$run/example.wav" --device cuda
```

Use `--steps 250` for the early connected fit, or `--width 64` for the smaller 2,000-update fit. Use `--split training-probe` with the connected panel to score the fixed training sample.

To reproduce the word controls, use `$module.prepare` for the original pauses, `$module.carriers` for running-speech excerpts, or `$module.carriers --isolated` for aligned isolated words. Each builder takes an output directory. Run `$module.fit DATA RUN`, then `$module.score RUN/model.pt RUN/test --split test`, `$module.controls DATA RUN/model.pt RUN/controls --split test`, and `$module.codec_boundaries RUN/test RUN/controls RUN/boundaries`. [Admission fingerprints](../../../datasets/review/content-speech.jsonl) · [Reserved word panel](data/panel.json)
