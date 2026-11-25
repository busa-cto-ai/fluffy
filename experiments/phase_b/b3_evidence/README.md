# B3 · Conversation with supplied English evidence

Fluffy answers four bounded spoken questions about office hours, badge collection, an access code and a light. Start the local microphone, ask “What time does the office open on Fridays?”, click **Swap facts**, and ask again. Click **Withhold notes** and repeat the same question to hear the abstention. “And now?” also tests whether the listener retains the prior question. You can also interrupt an answer with “Where can I pick up my badge?” The browser accepts up to two plain English excerpts and saves its rendered audio and timing locally.

## Friday-only retest

Use “The office opens on Fridays at seven.” and “The office opens on Fridays at eleven.” The badge excerpt keeps its tested wording, “Credentials are issued at the east entrance.” To isolate the office fact manually, edit the first excerpt and click **Supply notes**. The **Swap facts** button still swaps both examples, including east and west.

The same released checkpoint passed the 18-case primary speech replay with these simpler notes. With the badge excerpt held fixed, Whisper transcribed “The office opens at 7” and “The office opens at 11.” Removing the office note produced “I do not know” both with the badge note present and with the bank empty. [Primary retest](results/friday-only/primary.json)

For the matched browser check, the AudioWorklet receives the same 24 kHz question three times on its capture clock. The test hashes outgoing WebSocket PCM for each turn, checks the exact note revision, and scores the rendered reply with local English Whisper. A separate run uses just the badge note with the same question. The follow-up, spoken interruption and mid-answer revision controls use Chromium’s file-backed microphone. [Recorded question and script](data/friday-only/manifest.jsonl) · [Browser retest](results/friday-only/browser.json)

All five browser scenarios passed across 859 continuous capture frames with zero missing samples, late packets or missed playout slots. Interrupting the office answer stopped the old audio in 67.21 ms and produced “Use the east entrance.”

The first replay exposed a slow first codec tick after the laptop GPU had been idle. The server now warms simultaneous capture and synthesis in a disposable session before signaling microphone readiness. The new conversation starts with fresh turn state.

## What changes the answer

1. Frozen Mimi encodes incoming 24 kHz speech every 80 ms, including during playback. A trained turn router selects direct B2 speech or the evidence question listener. The listener produces a 192-dimensional acoustic state. A referential follow-up reuses the previous question state.
2. A CPU worker tokenizes each complete supplied excerpt (up to 256 UTF-8 bytes). Frozen BERT-Tiny has two bidirectional layers. The selected reader combines each full-passage token state and lexical embedding with its sentence mean and a second, sentence-local BERT view. It projects those features to a 64-dimensional key and value per token. The full context stays available when clauses refer to each other. The speech thread sees both passages in one revision. Superseding or withholding a bank invalidates the old revision.
3. The speech state passes through the frozen acoustic intent readout. A learned query over its soft intent probabilities attends to the token bank. Training supervises the supporting span and the spoken fact, with a learned null key for irrelevant evidence. An empty bank selects explicit abstention. Each tick during an answer can query the same cached bank again. A changed answer invalidates the previous playout epoch.
4. The selected content embedding drives an owned autoregressive Mimi-code generator. Colors use the B2 phrase generator. Seven other response units share an additional 4.42M-parameter voice head. Frozen Mimi decodes streamed PCM in the single SLT voice. This experiment tests selection among eight speakable facts plus “I do not know.” Whisper transcribes rendered audio offline. The live pipeline runs locally.

The speech branch here is the trained B2 listener/synthesizer with an added reader. The shared temporal Transformer in the full specification, unrestricted response composition and autonomous SEARCH/READ remain separate experiments. [Session](code/session.py) · [Text and cross-attention](code/span_reader.py) · [Streaming speech head](../../../src/synthesis.py)

## Data and verification

The question listener saw 135 admitted English recordings from three Flite speakers, with eight timing, level and noise variants each. It recognized all six reserved AWB questions in isolation. The confirmation panel uses existing OpenAI Marin recordings for three questions, AWB for the color question and follow-up, and independently worded notes. Only SLT supplied assistant targets. Paired training swaps facts without changing the acoustic input, neutral metadata or passage order. The reader never receives a gold span or answer from the browser. [Question scripts](data/curriculum.json) · [Notes](data/notes.json) · [Admission manifest](../../../datasets/review/b3-evidence.jsonl) · [Question results](results/questions/questions.json)

| Release test | Measured outcome |
| --- | --- |
| Matched microphone input | 18/18 spoken facts, including withholding, irrelevant-only notes and two identical follow-ups with different prior questions. [Primary](results/primary/report.json) |
| New note wording and independent passage order | 26/26 spoken facts. This panel stayed out of gradient updates and was reused for model selection. [Confirmation](results/confirmation/report.json) |
| Paced browser with supplied notes | Three scenarios passed. The user interruption cut the audible first answer in 72.42 ms. A separate mid-speech note swap changed the reply without another question. Across 514 capture frames, zero missing samples, late packets or missed playout slots. Supply-to-visibility ranged from 54.9 to 97.3 ms. Completed banks became visible after 40.0–89.9 ms on the paced tick. [Browser events and transcripts](results/browser/report.json) |
| B2 regression through the B3 endpoint | 10/10 browser scenarios, including seven audible interruptions and two unrelated corrections that required silence. The browser recorded 954 frames, zero missed slots and 60.42–105.12 ms render-stop latency. [No-tool controls](results/no-tool/report.json) |

After promotion to port 9021, all three evidence scenarios passed again. The microphone interruption stopped rendered speech in 82.42 ms. [Live endpoint verification](results/live-endpoint/report.json)

The paced trials use Chromium's file-backed microphone and the real WebSocket, GPU model and AudioWorklet. Stop time ends at the last audible browser-rendered sample. The prior physical microphone trial established B2. [Listen to the B3 interruption at browser playout](data/listening/interrupted-answer.wav). Three unlabeled B3 listening samples are available for independent transcription. [A](data/listening/A.wav) · [B](data/listening/B.wav) · [C](data/listening/C.wav)

## Experiment decisions

The first BERT reader got 14/18 spoken outcomes. Isolated output words were a source of transcription errors, so we trained complete answer phrases. With matched span supervision at 2,000 updates, the frozen BERT reader got 17/18 and 26/26, and the forward byte-GRU got 18/18 and 24/26. Pairing both facts in each training update brought the first BERT candidate to 18/18 and 26/26. These small repeated panels establish the mechanism and give no reliable estimate of a general encoder advantage. [BERT primary](results/bert-span-primary/report.json) · [BERT confirmation](results/bert-span-confirmation/report.json) · [GRU primary](results/gru-span-primary/report.json) · [GRU confirmation](results/gru-span-confirmation/report.json)

The harder passages contain two competing facts of the same type in one excerpt. The first paired reader scored 1/8 and 7/8 on two wording families, and 8/16 when the same sentences traded places. The promoted reader learned from passages with the supporting and distracting roles in either order, including distracting facts without a supporting fact. It used neutral carrier phrases and averaged weights from the latter half of training. The reader has 99,528 trained parameters above frozen features. It spoke **7/8, 8/8 and 16/16** on the corresponding tests. The remaining error was material. Given a Friday opening time of seven and a Monday time of eleven, it sometimes spoke eleven. Keep this as a regression for B4. The reversal panel was scored after the final training recipe was fixed. [Compared checkpoints and exact misses](results/comparison.json) · [Sentence-order control](results/sentence-order/report.json)

## Reproduce on the laptop

Run from the repository root using the B2 audio environment, cached Mimi, pinned BERT-Tiny, local Whisper small.en, FFmpeg with Flite and Playwright Chromium. The server loads the reviewed B2 listener and connected-speech checkpoints. Generate the B2 expanded training split with its documented data builder. Training and evaluation create new output directories. [B2 setup and commands](../b2_duplex/README.md) · [Encoder setup](../../../src/README.md)

```bash
m=experiments.phase_b.b3_evidence.code
python -m "$m.data" work/b3-data
python -m "$m.fit_audio" work/b3-data runs/b3-audio-01
python -m "$m.data" work/b3-phrases --phrases
python -m "$m.fit_audio" work/b3-phrases runs/b3-phrase-voice --voice-only
python -m "$m.route" runs/b3-router-temporal --contextual --temporal
python -m "$m.fit_spans" runs/b3-audio-01 runs/b3-averaged --device cpu --steps 5200 \
    --paired --relations --sentence --semantic --roles --average
python -m "$m.serve" --port 9021
```

For offline evaluation run the command below, then repeat with a new output directory and each of `--confirmation`, `--challenge`, `--transfer` or `--mirrored`. The JSON records the supplied text, input hashes, output hash, transcript and publication events. The comparator uses `fit_spans --encoder gru --steps 2000` without paired updates.

```bash
python -m "$m.evaluate" runs/b3-averaged/reader.pt runs/b3-replay \
    --voice runs/b3-phrase-voice/model.pt --route runs/b3-router-temporal/route.pt
python -m "$m.live_panel" build work/b3-browser
node experiments/phase_b/b3_evidence/code/browser.cjs work/b3-browser 9021
python -m "$m.live_panel" score work/b3-browser --out runs/b3-browser-scored
```
