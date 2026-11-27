# B4 · Conversation with autonomous handbook retrieval

Start with an empty evidence bank. Ask “What time does the office open on Fridays?” Fluffy must generate a query, choose the current handbook entry from conflicting editions, read it and speak its opening time. Interrupt with “Where do I go to collect my badge?” to hear the corrected answer. The live page shows candidate previews, the READ address and the accepted excerpt. [Local microphone trial](http://localhost:9023)

## What runs on the audio clock

| Stage | Learned behavior | Runtime contract |
| --- | --- | --- |
| Listen and route | The frozen B3 turn router and question encoder use incoming speech to choose an evidence question, a follow-up or the existing direct speech path. | An evidence turn with a referent starts one lookup. Each new turn clears the working bank. |
| SEARCH | A GRU predicts UTF-8 bytes and EOS. Each step receives the six acoustic intent probabilities. | One read-only handbook, up to 32 query bytes and four hits. The worker performs lexical search. |
| Select and READ | A pointer compares the speech state with frozen BERT-Tiny title features. Contextual preview features and learned WordPiece weights score edition suitability. Both topic and edition must outrank the null option. | Only titles and previews reach the selector. The ledger binds the selected slot to its search, source, version, scope and permitted section. This pilot reads the latest table, section `entry`, up to 256 UTF-8 bytes. |
| Answer | The frozen B3 reader uses the continuous acoustic state to attend to token-level passage evidence. A bounded fact readout conditions the trained SLT speech head, which generates Mimi codes. | The entire accepted bank becomes visible on an audio tick. Empty results and a declined READ yield “I do not know.” A correction invalidates outstanding work. |

The model never receives a question transcript or the expected source ID. Whisper small.en scores the generated English waveform after the trial. The speech path uses the same pretrained Mimi and BERT-Tiny and the same locally trained listener, reader and voice as B3. This is a modular feasibility model with four lookup topics and eight supported facts. Open-ended answers, multi-hop planning and selection across older search tables remain separate questions. [Session](code/session.py) · [Worker and address validation](code/runtime.py) · [Candidate and query heads](code/policy.py)

## Data and fit

The new heads have 111,996 trainable parameters. Training uses B3 training-split acoustic states and four query strings. Each topic has five title variants. Shared edition cues are crossed with nine matched suffixes, giving 720 synthetic title/preview combinations. Each update samples distractors, randomizes slots and sometimes omits the relevant current entry. The loss supervises query bytes, the chosen slot or null, topical relevance and edition status. The optimizer runs 1,000 updates with seed 151. Source IDs, READ bodies and evaluation microphones stay out of this fit. [Curriculum](data/training.json) · [Fit and hashes](results/policy/fit.json)

The primary handbook pairs identical titles with opposing facts. Reversing or shuffling hits tests position dependence. Exchanging previews alone moves the correct source while keeping bodies in place. Updating bodies alone changes the spoken answer behind the same source. Archive-only and empty packs test abstention. The reworded confirmation handbook informed model development. A separate handbook with new IDs, titles and previews was fixed before the final fit and scored after selection. Its prompts and answer inventory overlap the other panels. [Primary handbook](data/catalog.json) · [Development handbook](data/confirmation.json) · [Reserved handbook](data/reserved.json) · [Microphone files and evaluation keys](code/evaluate.py)

## Verified on the RTX 5090 Laptop

On 2026-11-26 the operator confirmed retrieval in the live laptop trial: “It works. I validated the retrieval.” The timing and counts below come from the automated trials.

| Test | Outcome |
| --- | --- |
| Matched trajectories | **29/29**. All 20 answerable turns chose the correct source. Opening rank one would select that source on 9/20 of the same lists. Eight missing or obsolete-source cases abstained and one direct turn made zero calls. [Primary traces and transcripts](results/primary/report.json) |
| Reworded and reserved handbooks | **4/4** on the development handbook after iteration and **4/4** on the separately held-back handbook. These are four known topics per handbook. [Reworded](results/reworded/report.json) · [Reserved](results/reserved/report.json) |
| Paced browser | **7/7 scenarios**, 847 continuous 80 ms frames, zero missing mic samples, late packets or missed playout slots. The badge correction interrupted an audible office answer in **88 ms**, then Fluffy said “Use the east entrance.” The follow-up “check again” initiated a second search about the prior referent. [Rendered audio](data/listening/interrupted-answer.wav) · [Browser scorecard](results/browser/report.json) |
| Delayed READ | The backend held the office READ across eight additional silent input ticks and the onset of a new question. Only the badge source reached the speaker. Whisper heard “Use the East entrance.” [Pending-request trace](results/superseded/report.json) |

The first fit passed 15/25 primary trajectories. Its incorrect badge query could still retrieve the right document, which is why we score the action independently of speech. Conditioning every byte on the input fixed query drift. The reworded previews subsequently exposed false abstentions. Separating topic and edition supervision and learning edition-token weights on matched suffixes fixed the four development cases. The training and panels share a small vocabulary. Transfer to unfamiliar wording and a broader range of speakers remains open. [Development scores and failures](results/development.json) · [Final totals and artifact hashes](results/summary.json)

## Reproduce

From the repository root, use the B2/B3 Python environment and build the released B3 checkpoints and training-state cache first. The paced browser run also needs Playwright Chromium. All commands use local assets. Use a fresh output directory for each run. [B3 prerequisites and commands](../b3_evidence/README.md#reproduce-on-the-laptop)

```bash
m=experiments.phase_b.b4_retrieval.code
python -m "$m.fit"
python -m "$m.evaluate" runs/b4-replay
python -m "$m.evaluate" runs/b4-reworded --handbook confirmation
python -m "$m.evaluate" runs/b4-reserved --handbook reserved
python -m "$m.interruption" runs/b4-pending
python -m unittest "$m.test_runtime"
python -m "$m.serve" --port 9023
```

With the server running, use a second terminal for the paced browser trial. The driver injects recorded questions at the microphone worklet, verifies the transmitted PCM hashes and records the audio rendered at playout. The scorer checks the issued query, selected source, version, event ordering, voiced answer, cut latency and frame continuity.

```bash
m=experiments.phase_b.b4_retrieval.code
python -m "$m.live" build work/b4-browser
node experiments/phase_b/b4_retrieval/code/browser.cjs work/b4-browser 9023
python -m "$m.live" score work/b4-browser --out runs/b4-browser-scored
```
