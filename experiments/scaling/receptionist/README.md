# Receptionist scaling study

Fluffy listens for a service, weekday and requested field, searches the supplied directory, opens an authorized schedule and selects a time or room from its text. A fixed pronunciation grammar converts that value to English. The packaged 3.52M-parameter acoustic renderer, including learned timing, predicts phoneme durations and Mimi latents. Frozen Mimi quantizes them into eight codes and decodes the audio. Kokoro supplies the single American-English reference voice during data preparation. Whisper transcribes generated audio during evaluation. [Session](code/session.py) · [Reader](code/evidence.py) · [Renderer](code/voice.py)

The reader studies test whether Fluffy preserves an answer across rewordings and changes the relevant answer after a handbook revision. The acoustic studies measure factual pronunciation, intonation, voice preference, when the caller has finished speaking and which information they request. [Natural telephone requests for both hours](telephone-listener.md) · [Binding a withdrawal to its field](field-binding.md) · [Which instruction applies and which fields are current](instruction-scope.md) · [How a handbook instruction changes the spoken answer](operator.md) · [When a missing field may inherit a value](inheritance.md) · [Governing rules across sentences](governing-rules.md) · [Weekday defaults and spoken exceptions](default-rules.md) · [Human callers requesting branch hours](human-hours.md) · [Opening and closing minimal pairs](field-pairs.md) · [Turn completion on handbook requests and spontaneous dialogue](turn-completion.md) · [Word position and caller pauses](weekday-position.md) · [Recognizing weekdays across callers](weekday-speakers.md) · [Verifying proposed spans](proposal-verification.md) · [Paired handbook rewrites](paraphrase-agreement.md) · [Wording inventory](wording-scale.md) · [Factual voice and prosody](phrase-coverage.md)

The [manuscript appendix](../../../archived/Fluffy_Scaling_Study.md) brings together the parameter inventory, voice and retrieval results, and the final matched speech-to-passage attention experiment.

## Data and controls

The joint-hours study compares independent and paired opening and closing selections over all clock occurrences. It tests new public notices, actual output speech and the earlier browser failures. [Training and evaluation](joint-hours.md)

The service eligibility study holds the voice and caller fixed while comparing which published opening and closing times the reader accepts for in-person visits. [Matched reader and caller comparison](service-entailment.md)

The clock-range study traces a public schedule from the selected source occurrence to audible speech. It compares format normalization, training on generated schedules, and a follow-up on closure and service-scope evidence. [Reader, utterance and transfer results](clock-ranges.md)

The mixed-notice study tests whether changing an opening rule preserves the other fields. It also follows eight independently published English schedules through source selection, span extraction and spoken answers, including empty-directory controls. [Paired training and transfer results](mixed-notices.md)

The decision-factor study tests whether labeling both the proposed action and its approval improves spoken answers after a withdrawal or restoration. It compares two seeds, reassigns actual handbook values, and checks named-branch retrieval, regular prose and generated speech. [Matched fits and caller recordings](decision-factors.md)

The token-pooling study asks whether the reader can distinguish cancelling a notice from refusing to cancel it. Four matched fits compare sentence averages with learned token weights. Changed and empty handbooks test what reaches speech. [Training, interventions and spoken comparisons](authority-attention.md)

The clock-role study crosses training vocabulary with assigning the same time to different fields. It compares independent opening, closing and combined requests, then moves schedules among three live sources with learned branch selection. [Training, source choices and spoken answers](clock-roles.md)

The notice-placement study trains the field and withdrawal decisions on 384 generated handbooks. It checks exact source spans after moving authority phrases, plays the consequences on a browser clock and separates current answers from withdrawn ones. [Matched reader training and playout](authority-placement.md)

The telephone channel study follows a caller's field selection through five revisions to the audible answer. It measures the effect of supplying the correct field and compares two matched listener fits using repeated or varied telephone audio. [Training and replay study](telephone-views.md)

The all-minute study tests two changes independently. One introduces every minute value into acoustic training. The other rehearses general English confirmations while learning schedules. Each of four continuations uses the same starting weights, update count and single output voice. [Training design and spoken evaluations](minute-curriculum.md)

The complete-schedule voice study crosses training on isolated or continuous references with rendering one clause or both clauses at a time. It evaluates both numeric values, pitch, intelligibility and changed handbooks using the same frozen Mimi codec. [Training and spoken schedule comparison](schedule-voice.md)

The recorded caller study tests whether an English turn warrants a schedule lookup. It compares unconditional dispatch with a learned gate on actual requests, unrelated turns and telephone sign-offs. The same study distinguishes a wrong source choice from an ambiguous spoken time. [Recorded callers, action decisions and acoustic controls](recorded-fields.md)

The training schedules assign independent values to editions. Deployment handbooks stay outside training. Partition whole times and room numbers across splits before generating any utterances. At evaluation, replay one unchanged caller recording against current, revised, empty, irrelevant, archived, swapped-description and missing-field evidence. Score the chosen source, passage span, spoken answer and abstention separately. [Dataset manifests](../../../datasets/receptionist-v1/README.md) · [Protocol](data/protocol.json)

## Development results

On 15 synthetic caller recordings, the first system selected the intended source on all 15 current and revised trials. It selected the correct value in both versions on 13/15 pairs. Whisper heard the correct utterance in both on 8/15 under the original scorer. All 15 empty-corpus calls produced an audible abstention. With the expanded renderer, the same recordings and grounding weights gave 11/15 correctly spoken revision pairs and 15/15 empty-corpus abstentions under a common scorer. [Paired spoken replay](results/voice-grounded-replay.json) This functional replay waits for the real worker and does not measure playout deadlines. [Replay report](results/development-speech-01.json)

Given the correct service, day and field, the learned reader selected the correct span or null on 926/1,200 development requests with frozen BERT-Tiny and 1,136/1,200 with frozen ModernBERT-base. The 1,200 requests share 80 passages. The acoustic listener with 450 original training questions reached 79/90 exact triples. Adding 675 caller variants under the same fitting recipe reached 74/90. The original listener remains the comparison checkpoint.

## Acoustic training and listening

A listener rejected the original generated “We open at nine ten a.m.” and judged the clean reference and its Mimi reconstruction good and remarkably similar. No listener transcript was recorded. Supplying the rejected model with exact reference timings still produced “nine a.m.” in the independent transcript. The first 650-step waveform-loss refinement recovered the time in this line, dropped the opening “we”, and transcribed the abstention as “I get no.” [Blind verdict](results/voice-review-01.json) · [Timing intervention](results/voice-timing-01.json)

The saved Mimi training codes also passed an endpoint check on all 51 development facts. Decoding the full streaming reference produced no additional samples louder than −40 dBFS beyond the training target. Thirty sequences had identical training and streaming codes over their shared frames. The lowest agreement was 96.5%. [Codec-target comparison](results/codec-target-check-01.json)

The longer experiment starts both runs at the same development-selected weights and uses the same optimizer schedule, batch size of 32 and 8,000 additional updates. One arm reuses the original 427 scripts. Each batch in the other arm draws 12 original and 20 enriched scripts. Compare previously rejected audio, additional time and room utterances, and the abstention under the same Whisper normalization. Only listening can establish whether the resulting voice is acceptable. [Matched training design](data/voice-scaling.json)

| Development comparison | Selected extra update | Exact Whisper transcripts of 51 factual utterances | Word error rate | Median aligned log-mel distance to Mimi control |
|---|---:|---:|---:|---:|
| Original renderer | 0 | 44 | 2.71% | 3.33 dB |
| Additional updates, original 427 scripts | 250 | 41 | 6.02% | 3.29 dB |
| 650-step waveform refinement, original scripts | 650 | 45 | 2.41% | 3.22 dB |
| Additional updates, expanded 2,993 scripts | 7,000 | 49 | 1.20% | 3.36 dB |

The expanded renderer recovered the full nine-ten utterance and preserved the separately scored, trained abstention. The clean reference scored 46/51 and Mimi's reconstruction 50/51 under the same recognizer. These counts measure recognition. The expanded run's spectral distance to the control changed little. In the second blind listen, the listener accepted only the codec reconstruction. Both generated voices fell below the clarity threshold, with a slight preference for the original. The 49/51 expanded renderer remains an intelligibility baseline. [Second blind verdict](results/voice-review-02.json) [Paired utterances and scores](results/voice-scaling-development.json) · [Training losses and selected weights](results/voice-training-comparison.json) · [Measured audio inventory](results/voice-data.json)

From the repository root, use the local Kokoro ONNX environment for the first command and the repository Mimi/PyTorch environment for the rest. The teacher expects the v1.0 ONNX model, aligned export and voices under `work/receptionist/teacher/`. Select a fresh run directory for each fit. The renderer checks the English media against the versioned SHA-256 manifests before encoding.

```bash
python -m experiments.scaling.receptionist.code.rich_teacher --workers 5
python -m experiments.scaling.receptionist.code.voice encode --rich
python -m experiments.scaling.receptionist.code.voice fit --parent runs/receptionist-voice-01/voice.pt --steps 8000 --out runs/receptionist-voice-long-01
python -m experiments.scaling.receptionist.code.voice fit --rich --parent runs/receptionist-voice-01/voice.pt --steps 8000 --out runs/receptionist-voice-rich-01
python -m experiments.scaling.receptionist.code.listening runs/receptionist-voice-dev-parent-full --voice runs/receptionist-voice-01/voice.pt --all
python -m experiments.scaling.receptionist.code.listening runs/receptionist-voice-dev-rich-full --voice runs/receptionist-voice-rich-01/voice.pt --all --controls-from runs/receptionist-voice-dev-parent-full
```

Keep raw audio, latents and alignments under `work/receptionist/`, candidate weights and listening WAVs under `runs/`, and reviewed metrics under `results/`. The B4 microphone model remains the feasibility comparison. Freeze the receptionist candidate before sealed evaluation and paced, interrupted playback. [B4 release](../../../models/README.md)


## Browser playout

The development browser trial uses the B2 AudioWorklet and real playout clock. One fixed caller asks for Monday's office opening time and interrupts with a request for Tuesday's room. With the **original** voice the worklet played “We open” before the interruption and then “Please use room 387.” The last sample of the old answer was audible 94 ms after correction onset. There were zero missed playout slots over 159 frames and two model ticks over 80 ms. This trial used injected microphone audio in Chromium. [Rendered-audio score and hashes](results/paced-parent.json) · [Fixture and scorer](code/duplex_probe.py) · [Local server](code/serve.py)


With the expanded renderer the same two captured inputs produced “We open at” before interruption, followed by “Please use room 387.” The old speech stopped 91 ms after correction onset. Chromium missed zero playout slots over 159 frames, with one model tick over 80 ms. This is one paced development replay. [Expanded renderer playout](results/paced-rich.json)

The 40,000-update voice replay used the same two captured questions, listener, retrieval head and reader. Chromium played “We open at” and then “Please use room 387.” The old answer stopped 85 ms after correction onset. There were zero missed playout slots over 159 frames and one model tick over 80 ms. [Long-run renderer playout](results/paced-long-wave.json)

In a three-turn Chromium call the CTC listener, categorical reader query and 40k voice with corrected “a.m.” pronunciation received the same Monday recording three times. The worklet captured identical question bytes. Its playout changed from “We open at 3.10 p.m.” to “We open at 11.30am.” when the same office handbook switched from revision 1 to 2. Removing the handbook produced “I don’t know.” The two changes arrived before their respective questions. Chromium missed zero of 326 playout slots. This is one development question replayed across three evidence states in one live session. [Captured audio, source bindings and timing report](results/paced-revision-top1.json) · [Pronunciation-only comparison](results/meridiem-long-development.json)


## Long waveform training

The next renderer starts at the expanded-data checkpoint. It learns from the waveform decoded by frozen Mimi, the quantized decoder input, and changes between successive acoustic frames. Each update draws four original and two enriched training examples. Deployment facts stay outside this process.

Run the command below with the local GPU training environment. It resumes from `training/last.pt` after an interruption. Every 500 updates it saves the model, AdamW state, step and CPU/GPU random state. Each session ends with a retained inference checkpoint and an independent decoding of 51 development facts plus the trained abstention. `progress.json` records those results. `training.log` contains the detailed output.

```bash
python -m experiments.scaling.receptionist.code.long_voice runs/receptionist-voice-long-wave-01 --parent runs/receptionist-voice-rich-01/voice.pt --controls runs/receptionist-voice-dev-parent-full
```

Evaluate at 2k, 5k, 10k, 15k and 20k updates. Continue in 5k increments up to 40k while the development curve moves. After at least 20k updates, the operational plateau requires the last three evaluations to span at most 0.08 dB median aligned log-mel distance, two exact utterances and 0.08 median pitch-contour correlation, with audible abstention transcribed correctly at all three. These are study thresholds for tracking optimization. The listening decision remains independent.

For the next blind review, consider the final three evaluated checkpoints that preserve the trained abstention and reach at least the original renderer’s 44/51 exact factual transcripts. Choose the lowest median aligned log-mel distance among those candidates, breaking ties at the earlier step. Compare it with the rejected expanded renderer and the accepted codec reconstruction at matched levels. The same opening time, closing time and room number appear in all three conditions. If no checkpoint qualifies, report the failed gate.

The run finished 40,000 updates (240,000 sampled utterances) on one laptop GPU. Mean training loss fell from 1.059 in the first 500 updates to 0.961 in the last 500. The 5,000-step checkpoint reached 2.89 dB aligned log-mel distance and 49/51 exact transcripts. At 40,000 steps, 48/51 utterances were acoustically closer to their matching codec controls than the expanded parent. The median distance was 2.95 dB and 46/51 transcripts were exact. All nine evaluations transcribed the abstention correctly. The final three distances spanned 0.086 dB, just outside the 0.080 dB stability threshold. Training ended at the budget. The late-checkpoint selection rule chose step 40,000 for listening. The better early score remains part of the comparison. [Complete curve and paired measurements](results/voice-long-wave-development.json)

In the separate punctuation check, the clean voice and its codec reconstruction agreed on a question-versus-statement terminal pitch change of at least one semitone in only 2/12 phrase pairs. The parent and the selected checkpoint each matched the direction on one of those two. This panel provides too few informative contrasts to establish better intonation. [Intonation probe](code/prosody_pairs.py)

### Clause timing

The pause panel uses four introductory clauses crossed with three endings. Each pair has identical words and differs by one comma. Both the clean reference and Mimi reconstruction lengthened the interior quiet gap by at least 50 ms in all 12 pairs. The 40k renderer did so in 5/12. Supplying the reference phoneme durations to the same acoustic weights recovered 12/12 and reduced median gap-change error from 175 ms to 15 ms. The measurement takes the longest interior quiet interval near the teacher’s aligned clause boundary. It excludes endpoint silence. [Matched gap measurements](results/pause-timing-intervention.json) · [Stimuli and measurement](code/pause_pairs.py)

The timing experiment fits a local convolution that adjusts the duration predicted for each phoneme. The original phoneme Transformer, acoustic Transformer and Mimi weights stay frozen. The optimizer sees the single reference speaker’s aligned durations. A separate set of paired sentences selects the checkpoint. Free-running development speech measures whether predicted timings recover audible pauses and preserve the factual utterances. [Training design and thresholds](data/timing-study.json)

After 15,000 updates the calibration rule selected step 12,000. Its 110,721 learned timing parameters recovered the audible pause in 12/12 development pairs from the words and punctuation alone. Median pause-change error against the codec control fell from 175 ms to 45 ms. Factual transcripts rose from 46/51 to 47/51 on the original pronunciation inventory, and the trained abstention remained correct. The experiment verified equality of every original renderer tensor. [Training curve and free-running results](results/learned-timing-development.json)

```bash
python -m experiments.scaling.receptionist.code.timing_data
python -m experiments.scaling.receptionist.code.fit_timing runs/receptionist-voice-long-wave-01/training/voice-step-040000.pt runs/receptionist-timing-01
python -m experiments.scaling.receptionist.code.pause_pairs render work/receptionist/pause-development-aligned
python -m experiments.scaling.receptionist.code.pause_pairs score work/receptionist/pause-development-aligned --out runs/receptionist-timing-01/dev-pauses --voice timing runs/receptionist-timing-01/voice.pt
```


## Weekday exceptions

The development comparison fixes nine handbooks, asks about all five weekdays in two wording families, and requires a different value for every exception. Across 90 recorded questions, always returning the default value would succeed 36 times. With the expanded voice and original listener, Whisper heard 75 correct answers. The listener trained with auxiliary word CTC supervision produced 78. It recovered all three request fields on 88/90 calls, up from 79/90. Both use audio alone at inference. The CTC system spoke all five answers correctly in 9/18 groups versus 10/18 previously. These are grouped measurements on one synthetic caller. [Complete weekday results](results/weekday-listening.json)

The longer reader run uses an additional 1,536 synthetic training schedule seeds with two revisions per seed. It retains the extractive span architecture and frozen ModernBERT weights. The generated training facts draw from the original training partition. The run checks the same 1,200 development requests and saves optimizer state every 500 updates. [Reader training](code/long_reader.py)

Across 12,000 updates, exact spans on the cached development passages rose from 1,136/1,200 to a peak of 1,174 at step 2,500. The final six checks stayed within two requests of that peak. In microphone replay, the selected reader answered both handbook revisions correctly on 13/15 questions, up from 12/15. Both readers abstained on all 15 empty-corpus trials. On the fixed weekday panel the longer fit spoke 77/90 answers correctly, versus 78/90 for its parent. With the correct source, day and field supplied directly, both readers found the right span on 44/45 distinct weekday cases. The longer fit gives no consistent end-to-end advantage on these development panels. [Reader curve, controls and spoken scores](results/reader-long-development.json)

### How the listener asks the reader

The span head learns from categorical day and field inputs. The original server passes the listener’s full probability distributions. The candidate setting `--reader-query top1` passes its most likely day and field in the same one-hot format used for training. Both paths use only speech and the authorized corpus at inference. The learned SEARCH query, returned candidates, chosen source and revision matched on every paired replay.

With the same 40k voice, CTC listener and longer-trained reader, exact spans in **both** editions improved from 72/90 to 83/90. Correctly spoken answers in both editions improved from 47/90 to 54/90. Across the separate weekday panel, spoken answers improved from 74/90 to 80/90. Both configurations abstained on 90/90 empty-corpus calls. The seven intervention conditions reuse the same 90 development recordings and one synthetic caller. Use `--reader-query top1` for the candidate in both `evaluate` and `serve`. The original soft setting reproduces the comparison. [Matched reports and gains and losses by condition](results/reader-query-development.json)

## Integrated development candidate

The frozen `receptionist-candidate-01` combines the learned timing correction, revised American-English pronunciation and categorical reader query. It transcribed exactly on 48/51 independently rendered factual utterances, answered 82/90 weekday questions correctly aloud and spoke both revised values on 65/90 pairs. The reader selected the right span in both versions on 83/90. Independent playback verified its three-turn handbook revision and removal. In the interruption replay it stopped the old answer in 97 ms but interpreted the caller’s room request as a closing-time request. The same utterance was understood in isolation. This regression motivates evaluation of the listener on continuous second turns with varied frame offsets. [Integrated scores, including the failed turn](results/candidate-development.json) · [Bundle and microphone command](../../../models/README.md#frozen-receptionist-development-candidate)

### Listener adaptation for interruptions

The second listener fit started from the CTC-trained acoustic listener. Each training example pairs an earlier question with a new request, varies the silence and shifts the recording within an 80 ms frame. Streaming Mimi retains its state across the turns. The optimizer mixes 16 isolated requests and 32 second turns per update. It learns only the requested site, weekday and field. The renderer, retriever, evidence reader and codec keep their original weights.

The 10,000-update run saved AdamW state and measured development accuracy every 500 updates. Step 5,500 retained 89/90 correct isolated requests and raised correct second turns from 259/270 to 265/270. The number of questions correct at all three sampled alignments rose from 81/90 to 86/90. By step 10,000, isolated accuracy had fallen to 77/90. Candidate 02 uses step 5,500. In a separate sweep of one room correction across 12 evenly spaced offsets, the adapted listener recovered 9/12, up from 7/12. The three remaining errors all classified the request as a closing time.

```bash
for split in train train-extra development; do
  python -m experiments.scaling.receptionist.code.turn_features "$split"
done
python -m experiments.scaling.receptionist.code.fit_turn_listener runs/receptionist-listener-ctc-01/listener.pt runs/receptionist-second-turn-listener-01 --steps 10000
python -m src.model_store prepare receptionist-candidate-02
```

The same fit command resumes its optimizer and deterministic batch schedule from `last.pt`. The separately saved `listener.pt` holds the best development checkpoint. [Admission and excluded training turns](../../../datasets/receptionist-v1/README.md#continuous-caller-turns) · [Selection rule and objective](code/fit_turn_listener.py)

On the same 90 development recordings, candidate 02 spoke 83/90 weekday answers correctly (36/36 defaults and 47/54 exceptions). Both revisions had the correct span on 84/90 pairs and a correct spoken transcript on 64/90, compared with 83/90 and 65/90 for candidate 01. Both abstained on every empty-corpus replay. Across 180 current and revised answers, 150 transcripts matched exactly. The earliest discrepancy on the 30 misses was the acoustic request on 2, the selected span on 8 and a transcript differing from the correct planned utterance on 20. In 11 of those last 20, Whisper wrote “ROM” for “room” and preserved the room number. The scorecard retains the strict errors and the transcripts of the same lines from the clean reference and codec.

The packaged candidate interrupted playback in 93 ms and the worklet captured the complete replacement, “Please use room 387.” A separate three-turn replay of the same question produced 3:10 p.m., 11:30 a.m. and “I don’t know” as the handbook changed and was removed. Each browser replay recorded one model tick above 80 ms and zero missed playout slots. The third blind voice review applies to both candidates because their renderer and codec hashes match. The final test remains sealed. [Matched scores, training curve and browser traces](results/candidate-02-development.json) · [Scorecard audit](code/listener_review.py)

### Third blind voice review

On “We open at nine ten a.m.” the listener preferred the codec reconstruction (1A) and called Fluffy (1B) a close second, with room to improve the pronunciation of “a.m.” On “If that time works, please repeat the room number,” the listener clearly preferred the codec reconstruction (2A) and described Fluffy (2B) as mumbled with some distortion. The 12/12 pause score establishes pause placement. Clarity within the longer utterance still needs work. Both sentences remain development probes. [Panel key, waveform hashes and listener comments](results/voice-review-03.json)

In an additional intonation panel, 12 of 64 question–statement pairs had a final pitch contrast of at least one semitone with the same direction in the clean voice and the codec. Fluffy matched that direction on 4/12. Its median contrast error was 3.26 semitones, compared with 2.19 for predicting zero contrast. These eight sentence prefixes and eight endings reuse vocabulary. The result shows a weakness in terminal pitch on this panel alongside the improvement in pause placement. [Protocol](data/pitch-confirmations.json) · [Pair measurements](results/pitch-confirmations-development.json)

On 24 development recordings (12 texts with and without a comma), Whisper recovered 24/24 codec controls and 0/24 complete Fluffy utterances. Supplying the model with exact reference phoneme timings also scored 0/24. Word error rates were 48.2% for free-running speech and 51.8% for teacher-timed speech. The pause could be in the right place while words on either side were unintelligible. [Matched transcripts and spectra](results/clause-parent-development.json)

The next acoustic fit uses 512 newly rendered longer utterances with the same speaker and corrected pronunciation alongside the original and enriched training audio. The words in the two blind listening examples stay out of training as complete sentences. The fitted phone context, duration weights and Mimi stay frozen. The 12,000-update run checkpoints every 500 updates and compares four checkpoints on 60 long calibration utterances, short factual speech and the abstention. [Sampling and selection](data/clause-refinement.json)

Reproduce the clause run from the repository root in the audio environment. The render step also uses the local Kokoro teacher. The final command verifies the eligible snapshot against the frozen parent weights.

```bash
python -m experiments.scaling.receptionist.code.clause_data
python -m experiments.scaling.receptionist.code.voice encode --encode-split train-clauses --speech-folder speech-meridiem-v2
python -m experiments.scaling.receptionist.code.long_voice runs/receptionist-voice-clauses-01 --parent models/weights/receptionist-candidate-02/voice.pt --controls runs/receptionist-voice-dev-meridiem-parent --clauses --speech-folder speech-meridiem-v2
python -m experiments.scaling.receptionist.code.select_clause_voice runs/receptionist-voice-clauses-01 --parent models/weights/receptionist-candidate-02/voice.pt --factual-comparison runs/receptionist-candidate-01/dev-facts/comparison.json
```

### Clause training results

The run trained 1,977,280 acoustic parameters. The 9,000-step checkpoint had the lowest calibration spectral error among the checkpoints that preserved the short factual and abstention criteria. The 12,000-step checkpoint made fewer word errors on longer sentences and lost three short factual transcripts relative to step 9,000. The release uses step 9,000. All four checkpoints and the parent transcribed “a.m.” at the end of all 14 morning utterances. Naturalness of those letters requires listening. [Selection criteria and complete curve](results/clause-refinement-development.json)

| Updates | Long calibration exact / 60 | Long word error rate | Median aligned spectral error | Short factual exact / 51 |
| ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 66.4% | 5.98 dB | 48 |
| 3,000 | 11 | 18.4% | 4.61 dB | 49 |
| 6,000 | 11 | 17.3% | 4.47 dB | 48 |
| 9,000 | 15 | 16.4% | 4.46 dB | 49 |
| 12,000 | 19 | 13.2% | 4.40 dB | 46 |

The separate development articulation panel covers 12 texts, each rendered twice with different punctuation. With the selected voice, word errors fell from 48.2% to 23.2%, exact transcripts rose from 0/24 to 4/24, and the codec control scored 24/24. Supplying exact reference durations raised the candidate to 7/24 and 20.1% word error. Free-running speech retained the audible pause on 12/12 pairs. A single listener's fresh blind panel covers the opening time, the previously mumbled clause and a second clause with different words. [Free-running and teacher-timed transcripts](results/clause-selected-development.json)

On a fixed sample of 30 training word sequences, each spoken with and without a comma, the selected renderer scored 42/60 exactly and 4.3% word error. The same renderer scored 15/60 and 16.4% on separate calibration wording. The 24 development recordings had 23.2% word error. The codec reconstructed all three cohorts with exact transcripts throughout. This gap motivates adding distinct sentence forms. These cohorts differ in wording and difficulty. [Generalization audit, denominators and hashes](results/clause-generalization.json)

### Integrated clause-trained candidate

Candidate 03 spoke the correct answer under **both** handbook revisions on **78/90** development recordings, up from 64/90 with candidate 02. Across all 720 matched replays, both bundles produced identical acoustic request fields, SEARCH queries, candidates, source and revision choices, evidence spans and planned response text. Changing the renderer improved what Whisper recovered from the audio. The 90 recordings come from one synthetic caller. Multiple trials reuse the same spoken answers.

On the weekday panel the new voice spoke 85/90 answers correctly, up from 83/90. It abstained on 90/90 empty corpora and 88/90 missing fields. Paced Chromium playback stopped the interrupted answer in 101 ms and spoke “Please use room 387.” The three-turn handbook replay changed from 3:10 p.m. to 11:30 a.m. to “I don’t know.” Both sessions recorded zero missed playout slots. On the 12 informative pitch contrasts the new renderer still matched the direction on four. [Matched integrated scorecard](results/candidate-03-development.json) · [Inference bundle](../../../models/receptionist-candidate-03.json)

### Competing rules inside a READ

An approved handbook can contain an obsolete schedule. These development panels ask whether the reader can identify the rule in force *after* SEARCH and READ have selected the right edition. They reuse 45 fixed recordings from one synthetic English caller across nine fictional handbooks.

- **Passage length and position.** Add four or fourteen superseded weekday schedules before, around or after the unchanged current rules. The largest documents use 424–444 of the 512 encoder positions including metadata. A procedural control adds fourteen sentences without schedule values. An archive-only control has no supported answer. Every distinct body has its own revision. [Protocol](data/passage-context.json)
- **Status swap.** Put two copies of the same rules, with different values, in one passage. Exchange only the words “Current” and “Superseded.” A pair passes when Whisper recovers the correct spoken answer in both revisions. [Protocol](data/passage-status.json)

Candidate 03 selected the correct source and revision in all 360 length-panel replays. It spoke 42/45 ordinary answers correctly, 39/45 with procedural text and 12–14/45 with fourteen obsolete schedules. It abstained on 0/45 history-only replays. Even with the exact weekday and field supplied, it selected obsolete text on all 45 history-only probes. On the status swap it spoke both answers correctly on 5/45 pairs. [Reader and spoken scores](results/passage-context-parent-development.json)

Updating the whole span reader on 512 additional fictional training handbooks improved its new calibration score from 296/1,200 to 1,198/1,200 at step 6,000. At that step ordinary development accuracy fell from 1,174/1,200 to 1,124/1,200. No updated checkpoint met the ordinary accuracy requirement. A second fit freezes the original reader and learns one sentence-level applicability score from the first and mean contextual token vectors. A sentence classified as superseded is ineligible to supply the answer to a current-schedule question. ModernBERT still encodes the entire passage, and the reader can always select its null answer. [Whole-reader selection](data/passage-reader-fit.json) · [Sentence classifier](code/applicability.py)

#### Reproduce the context comparison

Use the audio environment from the repository root. The first fit saves its optimizer every 500 updates. The sentence classifier saves every 250. The original fit and the wider-language fit each start from candidate 03's span weights. Generated feature banks live under `work/`. The commands below expect a fresh cache and fresh replay directories.

```bash
ex=experiments.scaling.receptionist.code
parent=models/weights/receptionist-candidate-03
cache=work/receptionist/banks/context-reader-01
run=runs/receptionist-context-01
wide=runs/receptionist-context-language-01
python -m "$ex.context_fit" cache "$parent" "$cache"
python -m "$ex.context_fit" fit "$parent" "$cache" --out "$run/training"
python -m "$ex.applicability" cache "$parent" "$cache/sentences.pt" --previous "$cache"
python -m "$ex.applicability" fit "$parent" "$cache/sentences.pt" --out "$run/applicability"
python -m "$ex.status_language" extend "$parent" "$cache/language.pt" --features "$cache/sentences.pt"
python -m "$ex.status_language" fit "$parent" "$wide/applicability" --features "$cache/language.pt"
python -m src.model_store prepare receptionist-candidate-05
bundle=models/weights/receptionist-candidate-05
python -m "$ex.evaluate" runs/receptionist-candidate-05/passage-context --model-dir "$bundle" --panel passage-context
python -m "$ex.evaluate" runs/receptionist-candidate-05/passage-status --model-dir "$bundle" --panel passage-status
python -m "$ex.context_review" oracle "$bundle" runs/receptionist-candidate-05/passage-oracle.json
```

The `weekdays` and `interventions --recordings 90` panels check ordinary questions, corpus revisions, missing fields and empty corpora on the same bundle. The `status_language transfer` command accepts multiple reader checkpoints. Its `--crossed` diagnostic presents every wording and both status-label positions on each handbook and supplies a separate reference with perfect status labels. The reference still has to extract the correct time or room from the text.

The classifier has 1,537 trainable parameters, one scalar bias plus two 768-dimensional weights. It applies to the receptionist's current-schedule requests. It receives no weekday, field, source identifier or authority flag. A request for historical hours would need an explicit change of question scope. Every token remains in the bidirectional encoder input. The applicability mask acts on the extractive answer head when it chooses a sentence. [Implementation](code/evidence.py)

#### Status wording and transfer

Candidate 04 trained its sentence classifier on 12,101 contextual sentence examples. It correctly classified all 1,799 calibration sentences from the same wording distribution. On the development label “Superseded” it still abstained on 0/45 history-only calls and spoke both answers on 5/45 status-swap pairs. The study retains this failed candidate alongside the parent.

Candidate 05 uses the same 1,537 new parameters and a broader vocabulary of 18 current and 18 obsolete labels. Its training vocabulary deliberately includes “Superseded.” On the original 45 recordings, correct spoken answers went from 14 to 37 with the current rule first, from 14 to 34 with it in the middle, and from 12 to 38 with it last among fourteen superseded schedules. History-only abstentions went from 0 to 45. With identical rule wording and only the two edition labels exchanged, it spoke the correct answer under **both** revisions on 23/45 pairs, up from 5/45. These results measure adaptation to the status vocabulary used on that panel.

On 24 fresh fictional handbooks the evaluation also supplies the exact day and field and tests three held-out pairs of status phrases. An initial assignment places one wording and position on each handbook. A follow-up crosses all six combinations with each of the same 24 handbooks. The 1,800 answerable pairs in the crossed study reuse passages and questions. Correct spans under both versions rose from 232 to 536. With the new classifier, a status label at the beginning gave 428/900 and one at the end gave 108/900. For “Replaces the previous edition” versus “Replaced by the latest edition” the score fell from 62/600 to 17/600. Supplying perfect sentence-status labels to the original extractor reached 1,343/1,800 on answerable pairs and just 8/360 nulls on pairs with a missing field. Both status interpretation and field extraction still limit transfer. [Training vocabulary and held-out phrases](data/passage-status-language.json)

Candidate 05 passed the six development criteria across 1,170 matched microphone replays. The ordinary panels retained 85/90 weekday answers, 78/90 pairs with both revisions spoken correctly, 90/90 empty-corpus abstentions and 88/90 missing-field abstentions. All upstream listener and retrieval decisions matched candidate 03. The voice and codec hashes are identical. [Full scorecard](results/candidate-05-development.json) · [Narrow-vocabulary comparison](results/candidate-04-development.json)

In paced Chromium playback, an interruption stopped the old answer in 82 ms and the replacement said “Please use room 387.” On a separate connection the same recorded question received “7:40 a.m.,” “I don’t know,” then “7:40 a.m.” as the current rules were withdrawn and restored. All three turns read the same source ID at successive revisions 201, 202 and 203. The ordinary revision and removal replay also passed. All three sessions recorded zero missed playout slots. The interruption and long-passage sessions each recorded one model tick above 80 ms. The long-handbook demo starts in its own collection using `--passage-context`. [Playback scores and model hashes](results/candidate-05-development.json) · [Local microphone instructions](../../../models/README.md#frozen-receptionist-development-candidate)

#### When the requested field is missing

In 360 paired missing-field requests, candidate 05's reader explicitly selected the null answer on both revisions in 71 pairs. The response grammar also says “I don't know” when the extracted span cannot form a valid answer. Counting both routes, the isolated voice output abstained on both revisions in 248/360 pairs. Of 720 individual requests, 170 returned a null span, 376 returned an unrenderable span, and 174 produced an unsupported factual reply. These counts reuse the recorded audio for each distinct reply. [Decision and waveform audit](results/answerability-development.json)

The separate end-to-end replay used 36 distinct question recordings from one synthetic caller, each with two handbook revisions. The model opened the intended source on all 72 replays. Whisper heard an abstention on 20/24 missing-field trials and an unsupported closing time on the other four. On supported questions it heard the correct answer on 22/48 trials, including both revisions for 8/24 questions. [Replay design](data/answerability-audio.json) · [Replay counts and four unsupported transcripts](results/answerability-development.json)

On those same 72 trials we independently supplied the annotated request (day and field), the annotated status of each sentence (current or superseded), or both. The recorded listener had already identified the intended site, day and field on every trial. With the source and revision fixed, supplying only sentence status raised correct **planned** answers from 23/48 to 40/48 on supported questions and abstentions from 20/24 to 21/24 on missing fields. All eight remaining supported errors selected the requested field for a different day. All three remaining unsupported answers selected a different field for the requested day. The alternative plans reuse the matched reader decisions and span weights. The original arm reproduces every microphone span and plan. [Trial-level interventions](results/reader-counterfactual-development.json) · [Reproduce the comparison](code/reader_counterfactual.py)

#### Comparing rules within a retrieved passage

The experimental reader adds 333,061 trainable parameters to candidate 05's 234,881 frozen reader parameters. Four learned weights per token let it pool different parts of each sentence. One four-head bidirectional Transformer layer compares those sentence representations and a learned null choice after the READ arrives. The acoustic day and field query the resulting keys. A learned sentence-status score influences the selection. The original token-boundary heads extract the value from the selected sentence. This changes how the reader uses the same 512-position text bank. The speech model, voice, text encoder, SEARCH and READ stay fixed. [Sentence reader](code/rule_reader.py)

The first fit used 1,024 fictional training handbooks, yielding 1,792 passages. Training requested every weekday and field, including explicit whole-day replacements where one detail was absent but appeared in the default rule. All 6,000 updates completed. Calibration selected step 2,500. On 96 fresh handbooks the exact supported span count rose from 1,169/1,999 to 1,374/1,999. Explicit nulls on missing fields rose from 166/521 to 472/521. Ordinary supported spans fell from 157/160 to 138/160. In matched recorded calls, it answered 25/48 supported revision trials correctly aloud, up from 22/48, and abstained on 24/24 missing-field trials, up from 20/24. Ordinary weekday spoken answers fell from 85/90 to 79/90. [Training design](data/reasoning-reader.json) · [First reader scorecard](results/reasoning-reader-development.json)

The second fit uses the same architecture and training budget. It balances ordinary handbooks, archive distractors and competing editions in each batch. On the ordinary and archive examples it also learns candidate 05's sentence probabilities for requests where candidate 05 selected the correct sentence or null. Its calibration rule checks ordinary and archive accuracy separately. A second, independent roster of 192 development handbooks compares all three readers after selection. [Rehearsal and confirmation design](data/reader-rehearsal.json)

```bash
python -m experiments.scaling.receptionist.code.reasoning_data runs/receptionist-reasoning-01/banks --parts fit calibration fresh_development
python -m experiments.scaling.receptionist.code.reasoning_fit runs/receptionist-reasoning-01
python -m experiments.scaling.receptionist.code.reasoning_review runs/receptionist-reasoning-01
python -m experiments.scaling.receptionist.code.reader_rehearsal runs/receptionist-reader-rehearsal-01
python -m experiments.scaling.receptionist.code.reasoning_fit runs/receptionist-reader-rehearsal-01 --rehearse-with runs/receptionist-reasoning-01/banks
python -m experiments.scaling.receptionist.code.reasoning_review runs/receptionist-reader-rehearsal-01 --first-run runs/receptionist-reasoning-01
python -m experiments.scaling.receptionist.code.reasoning_review runs/receptionist-reader-rehearsal-01 --handbook-controls
python -m experiments.scaling.receptionist.code.reader_wording runs/receptionist-reader-rehearsal-01
```

Rehearsal completed all 6,000 updates. Step 500 won selection on calibration while preserving ordinary and archive supported-span accuracy there. The spoken rows below use the same recorded inputs, retrieved sources and frozen voice. The independent text rows use known weekday and field, with 15 queries per passage. A pair counts as correct only when the reader selects the exact span, or explicitly returns null, on **both** revisions. [Selected experimental weights](../../../runs/receptionist-reader-rehearsal-01/training/reader-000500.pt)

| Development outcome | Candidate 05 | First reader fit | Balanced rehearsal |
| --- | ---: | ---: | ---: |
| Correct spoken answer on supported revision calls | 22/48 | 25/48 | 32/48 |
| Correct spoken answer on both revisions of the same supported question | 8/24 | 10/24 | 11/24 |
| Spoken abstention on missing-field calls | 20/24 | 24/24 | 24/24 |
| Correct spoken answer on ordinary weekdays | 85/90 | 79/90 | 83/90 |
| Exact supported span across the independent confirmation panel | 1,774/3,455 | 1,985/3,455 | 2,170/3,455 |
| Explicit null when the field is missing on confirmation | 494/865 | 791/865 | 789/865 |
| Exact supported span under both confirmation revisions | 100/1,197 | 363/1,197 | 337/1,197 |
| Explicit null under both confirmation revisions | 86/243 | 208/243 | 206/243 |

Of 48 supported recorded trials, the rehearsal reader planned 33 correct answers. It selected six obsolete sentences, returned null six times, and selected a different day's value three times. Whisper transcribed 32 of the 33 correct plans exactly. On the independent mixed panel, rehearsal improved aggregate support and abstention over candidate 05. Within its ordinary subset, exact supported spans fell from 629/640 to 618/640. Within passages containing archive distractors they fell from 374/421 to 331/421. Candidate 05 remains the active receptionist. [Matched scores, remaining errors and both-revision decisions](results/reader-rehearsal-development.json)

The separate standard handbook regression replayed 90 recorded requests in seven corpus conditions. Both readers abstained aloud on 90/90 empty-corpus calls and selected the same sources and revisions throughout. Across these 630 trials the rehearsal reader gained two correct spoken responses and lost three. Correct spoken answers under both standard handbook versions went from 78/90 to 77/90. [Corpus controls and matched speech scores](results/reader-rehearsal-handbooks.json)

**Effect of status wording.** In a post-hoc control, we replaced only the two status phrases in each of the 96 conflicting-edition confirmation handbooks with the familiar words “Current” and “Superseded.” Replacing those words back reproduced each original passage character for character. Every fact, expected value, exception, label position and sentence order stayed fixed. The rehearsal reader selected the exact supported span under both revisions on 337/1,197 pairs with the original wording and 815/1,197 with familiar wording (28.2% to 68.1%). For “Published for forthcoming visits” versus “Published for past visits,” the change was 22/350 to 245/350. Across all missing-field pairs, explicit abstention under both revisions moved from 206/243 to 199/243. These are text-side measurements with the intended request supplied. They localize a transfer problem in how the reader interprets status wording. [Paired wording control](results/reader-wording-development.json)

### Learning which edition applies across different wording

The rehearsal reader supplies the starting weights. An additional 216,449 parameters adapt the sentence keys and status scores once per READ. Each training handbook has two editions with contradictory facts. Both editions appear with natural wording and with the familiar labels “Current” and “Superseded.” The adapter learns the correct sentence or abstention, the status of each sentence and the frozen reader's distribution on the familiar wording when it identifies the correct sentence. The deployed reader receives only the actual passage. [Data and checkpoint selection](data/status-alignment.json) · [Training code](code/status_alignment.py)

Run the commands from the repository root in the local Mimi/PyTorch environment. They rebuild the text banks, checkpoint every 500 updates and score the generated speech with local Whisper. The second command compares the rehearsal reader with trained weights on recordings paired with all six reserved wording templates. When the primary selection retains step zero, this comparison uses the trained checkpoint with the smallest drop in supported exact-span accuracy on the ordinary and archive calibration controls.

```bash
python -m experiments.scaling.receptionist.code.status_alignment runs/receptionist-status-alignment-01
python -m experiments.scaling.receptionist.code.status_alignment_audio runs/receptionist-status-alignment-01
python -m experiments.scaling.receptionist.code.status_abstention runs/receptionist-status-alignment-01
```

All 12 trained checkpoints reproduced the rehearsal reader's 600/600 supported spans on ordinary calibration documents. Every checkpoint lost supported answers when the handbook contained archive distractors. The primary rule retained the rehearsal reader. The step-5,000 checkpoint had the smallest drop, from 428/448 to 420/448, and continued to a diagnostic comparison. The release still uses candidate 05. [Primary selection](results/status-alignment-development.json)

| Development measure | Rehearsal reader | Step 5,000 |
| --- | ---: | ---: |
| Exact span under both editions, six new wording templates | 455/1,420 | 519/1,420 |
| Correct abstention under both editions when the field is missing | 324/380 | 236/380 |
| Correct spoken answer on supported new-wording calls | 27/48 | 30/48 |
| Correct spoken answer under both editions on those calls | 9/24 | 9/24 |
| Spoken abstention on missing-field new-wording calls | 23/24 | 17/24 |
| Correct spoken answer on supported calls in the earlier revision panel | 32/48 | 35/48 |
| Correct ordinary weekday utterance | 83/90 | 85/90 |

The text panel covers 120 independent fictional handbooks, each with two revisions and 15 requests. The new-wording audio subset uses 36 existing English recordings and the same voice in both arms. Both readers opened the correct source and revision on all 72 audio trials. Whisper scored each reader's actual output waveform. [Trial counts, wording breakdown and audio fingerprints](results/status-alignment-audio.json)

**Does the reader rank the evidence better?** On 2,840 supported decisions, the adapter reduced abstentions from 564 to 48. When both readers had to select a written span, the rehearsal reader chose the correct fact 1,731 times and the adapter 1,729 times. A second control adjusted only the adapter's abstention score to match the rehearsal reader's 284/334 missing-field abstentions on calibration. On the reserved wording, the adjusted adapter abstained correctly under both revisions on 269/380 missing-field pairs, below the rehearsal reader's 324/380. The observed gain in supported answers primarily reflects a greater willingness to answer. The next training target is to rank the current fact above the otherwise equivalent obsolete fact when both are present. [Ranking and abstention controls](results/status-alignment-abstention.json)

### Ranking current and obsolete facts

The frozen rehearsal reader decides whether the passage supports the spoken request. A new head scores written sentences using the existing per-sentence keys and the first, mean and last token features from its span bank. The highest written score keeps its original margin against abstention. Both reader fits updated the same head for 6,000 steps on identical batches. The listwise loss compares the correct sentence to all other sentences. The contrastive fit adds a penalty when the corresponding obsolete sentence competes with the correct one. The opposite revision identifies that competitor during training. [Model](code/fact_ranker.py) · [Data, controls and selection](data/fact-ranking.json)

```bash
python -m experiments.scaling.receptionist.code.fact_rank_fit runs/receptionist-fact-rank-01
python -m experiments.scaling.receptionist.code.fact_rank_review runs/receptionist-fact-rank-01
```

The text comparison used 96 fresh handbooks with eight reserved wording pairs. Each appeared with its editions in consecutive blocks and with competing versions of each rule together. Moving a sentence preserved every fact, status and expected answer. Each count below requires success under **both** status swaps for a supported question, out of 1,137 pairs per layout.

| Measure | Rehearsal reader | All sentences | All sentences + obsolete twin |
| --- | ---: | ---: | ---: |
| Ranked current above obsolete, blocked | 837 | 851 | 855 |
| Ranked current above obsolete, interleaved | 864 | 860 | 872 |
| Exact span when required to answer, blocked | 684 | 752 | 698 |
| Exact span when required to answer, interleaved | 688 | 745 | 709 |
| Exact span with normal abstention, blocked | 487 | 516 | 496 |
| Exact span with normal abstention, interleaved | 511 | 525 | 508 |

The extra pairwise loss improved ordering between the two editions. The listwise fit more often selected the right fact from the entire handbook. Its advantage over the contrastive fit in forced exact spans across both editions was 4.75 percentage points on blocked passages and 3.17 on interleaved passages. Paired 95% bootstrap intervals across handbooks were 3.14–6.58 and 1.48–4.95 points, conditional on these eight wording templates and this training seed. Each fit preserved the parent's text-side abstention decisions on every trial. [Scores by wording, layout and checkpoint](results/fact-ranking-development.json)

On the interleaved microphone panel, all three readers opened the correct source and revision on 96/96 trials. Whisper recovered the correct utterance on 25/64 supported calls with the rehearsal reader, 27/64 with listwise training and 28/64 with the extra pairwise loss. Both trained arms answered correctly under both editions on 12/32 questions, up from 11/32. They spoke an abstention on 32/32 missing-field calls, up from 31/32. The frozen reader returned no span on 21/64 supported calls in every arm. Correctly identifying support remains a separate constraint on spoken accuracy. [Matched microphone results](results/fact-ranking-development.json)

One caller asked “On Monday, when do the doors of the office close?” Both editions contained both times. Reversing the two status labels changed which time applied. The rehearsal reader said 3:10 p.m. both times. The listwise reader said 3:10 p.m. for the first edition and 11:30 a.m. for the second. [First recorded answer](../../../runs/receptionist-fact-rank-01/listwise/interleaved-rules/development-slt-1-0-0-1-supported_first.wav) · [Answer after the status swap](../../../runs/receptionist-fact-rank-01/listwise/interleaved-rules/development-slt-1-0-0-1-supported_second.wav)

### Matched supervision for question intonation

The clause-trained voice used 3,505 recordings. Its 539 distinct questions had no statement with the identical words. The new inventory supplies 512 training recordings and 128 calibration recordings in the same American-English voice, with teacher phoneme durations and half a second of trailing silence. Each word sequence appears twice, once with a period and once with a question mark. The calibration prefixes are separate from training. [Recipe and qualification rule](data/intonation-pairs.json) · [Training manifest](../../../datasets/receptionist-v1/meridiem-v2/train-intonation.jsonl) · [Calibration manifest](../../../datasets/receptionist-v1/meridiem-v2/calibration-intonation.jsonl)

Only 55/256 training pairs and 16/64 calibration pairs produced a pitch contrast of at least one semitone in the same direction in the reference and its frozen Mimi reconstruction. Of the 55 training contrasts, 23 moved upward and 32 downward relative to the statement. The current renderer matched 10/16 calibration directions, the same count as always predicting a more rising question. The raw targets, their codec representations and the checkpoint baseline are ready for a prospective prosody fit. [Reference measurements](results/intonation-data.json) · [Codec controls and frozen-voice baseline](results/intonation-targets.json)

To rebuild the pitch data, render with the local Kokoro teacher first. Then use the Mimi/PyTorch environment for encoding and measurement. Each encoder call verifies its manifest and audio hashes.

```bash
python -m experiments.scaling.receptionist.code.intonation_data
python -m experiments.scaling.receptionist.code.voice encode --encode-split train-intonation --speech-folder speech-meridiem-v2
python -m experiments.scaling.receptionist.code.voice encode --encode-split calibration-intonation --speech-folder speech-meridiem-v2
python -m experiments.scaling.receptionist.code.intonation_targets models/weights/receptionist-candidate-05/voice.pt runs/receptionist-intonation-data-01/controls.json
```

#### Voice training and listening procedure

The intonation fit updates 1,977,280 acoustic-renderer parameters for 9,000 steps. Each batch contains a factual reply, a longer clause and two word-matched question/statement pairs. A waveform loss compares periodicity near the end of each paired utterance. The phoneme encoder, durations, Mimi codec, reader and listener stay fixed. The calibration rule selects one of three saved snapshots for a separate development replay. Whisper transcribes the generated WAVs, the clean teacher WAVs and the teacher WAVs reconstructed through Mimi. [Training and selection rules](data/intonation-fit.json)

With the parent weights, pitch targets and prior voice controls present, run the following from the repository root. Add `--reviews-only` to assess an already completed fit. The four blinded files in the run's `listen/` folder each contain the same words spoken as a statement and then as a question. The phrases are selected from the reference recordings before comparing model outputs.

```bash
python -m experiments.scaling.receptionist.code.pitch_session runs/receptionist-pitch-fit-01
```

| Calibration measure | Candidate 05 | 3,000 updates | 6,000 updates | 9,000 updates |
| --- | ---: | ---: | ---: | ---: |
| Whisper word errors across 872 words | 205 | 138 | 120 | 117 |
| Pairs with the reference direction of pitch change (of 16) | 10 | 8 | 8 | 9 |
| Median absolute error in the pitch contrast (semitones) | 3.14 | 3.00 | 3.14 | 1.86 |

All three snapshots produced clearer transcripts on calibration. None passed the required improvement over 10/16 pitch directions. The predefined rule carried step 9,000 forward for a development comparison only. The active receptionist uses candidate 05.

On the separate 128-utterance development panel, Whisper word error fell from 42.9% to 27.8%. The clean teacher scored 0.25% and its Mimi reconstruction scored 1.35% on the same phrases. The challenger matched the reference direction on 8/12 qualified pairs, up from 4/12. The four additional successes were all questions with more upward pitch movement relative to the matching statement. These 12 pairs come from one voice and reuse words and phrases. [Matched waveform and pitch scores](results/intonation-fit-development.json)

Pooling the statement and question readings for each of the 64 word sequences, 48 had fewer transcription errors, six tied and ten had more. Word errors fell from 176 to 123 on statements and from 174 to 104 on questions, each across 408 reference words. All eight tested sentence openings had fewer aggregate errors. The same openings and endings recur across this panel. [Confirmation scripts](code/prosody_pairs.py) · [Paired audio reports and hashes](results/intonation-fit-development.json)

Both voices produced exact Whisper transcripts on all 26 isolated opening and closing times. On 25 room directions the full-sentence count fell from 23 to 22. Whisper recovered all 25 room numbers from candidate 05 and 24 from the challenger. The other discrepancies were transcriptions of the word “room” as “ROM” or “RUM.” For room 386, candidate 05's isolated transcript was exact. Its recorded weekday replays produced “Please use ROM 386.” The challenger's isolated transcript lost the number. [Candidate 05 isolated phrases](../../../runs/receptionist-candidate-03/dev-facts/comparison.json) · [Candidate 05 weekday traces](../../../runs/receptionist-candidate-05/weekdays/traces.jsonl) · [Challenger isolated phrases](../../../runs/receptionist-pitch-fit-01/dev-009000/comparison.json)

The challenger still spoke “I don't know” correctly. On 60 longer clauses, word error rose from 16.4% to 17.1%. [Factual, clause and acceptance checks](results/intonation-fit-development.json)

**Listening verdict.** One listener found all four clips very similar. Their final picks, 1A and 2B, favored candidate 05 by a very small margin. They could understand the speech and described a digital, croaking sound during words. Candidate 05 remains the active voice. [Listener's words and decoded choices](results/voice-review-04.json)

All four listening files had at least 4.2 dB of peak headroom. The streaming decoder reproduced all eight original renditions sample for sample. Decoding the same predicted codes in one call changed the waveform by at most 0.13% relative RMS across the eight comparisons. PCM overload and framewise decoding are therefore unlikely explanations for the reported sound in these files. Its origin remains open. A level-matched comparison uses the same statement in the clean teacher recording, its Mimi reconstruction, and candidate 05. [Waveform checks and listening files](results/voice-review-04.json)

#### Which Mimi inputs carry the difference?

On “I can check the room number,” the listener described the reference and its Mimi reconstruction as virtually identical and heard a rough, croaking sound in candidate 05. Fluffy uses contextual phoneme embeddings and durations to predict a 512-dimensional acoustic vector per 80 ms frame. Mimi's frozen quantizer converts it into eight integers. The auxiliary first-codebook classifier contributes to training. Its logits are discarded in the inference path. [Listening verdict](results/voice-review-04.json) · [Renderer](code/voice.py)

We regenerated the reference to recover its phoneme durations and verified that the PCM matched the recording. Then we supplied those durations to Fluffy and exchanged aligned code groups while holding Mimi's decoder fixed. The free-running control reproduced the reviewed Fluffy waveform exactly.

| Durations | Codebook 0 | Codebooks 1–7 | Aligned log-mel error versus the Mimi reference | Listener's assessment |
| --- | --- | --- | ---: | --- |
| Predicted | Fluffy | Fluffy | 4.28 dB | Worst |
| Reference | Fluffy | Fluffy | 4.02 dB | Some croaking, tied with the next clip |
| Reference | Reference | Fluffy | 3.89 dB | Some croaking |
| Reference | Fluffy | Reference | 0.42 dB | Excellent, tied with the all-reference clip |
| Reference | Reference | Reference | 0.00 dB | Excellent |

With durations held fixed, replacing the seven acoustic codes together was sufficient for the listener to rate the result as highly as the reference on this sentence. Correcting durations alone helped and left audible roughness. The experiment identifies the group that carries the audible difference. It leaves open which of the seven codes, which frames, or which upstream predictions need improvement. Reproduce the comparison with the local teacher and audio dependencies using `python -m experiments.scaling.receptionist.code.codebook_texture runs/receptionist-codebook-texture-01` and a fresh output directory. [Listener's ranking](results/voice-review-04.json) · [Measurements and WAV hashes](results/codebook-texture-development.json) · [Probe](code/codebook_texture.py)

We repeated the four reference-timed conditions on the 51 existing development replies, covering 13 opening times, 13 closing times and 25 room directions in the same voice. On every reply, supplying reference codes 1–7 gave a smaller aligned log-mel error than supplying reference codebook 0 alone. Median errors were 2.63 dB with all eight codes predicted, 2.64 dB with only codebook 0 supplied, and 0.11 dB with codes 1–7 supplied. This comparison measures spectral distance. Human listening covered the original sentence. To reproduce the factual panel, use the same command with a fresh run directory and `--facts`. [All 51 paired results](results/codebook-texture-facts-development.json)

#### Learning the seven acoustic codes

The next fit starts at candidate 05. A 344,512-parameter convolutional network reads three neighboring renderer frames and adds a correction to the input of Mimi's seven acoustic codebooks. The fit uses the frozen centroids to supervise all seven symbol choices, the acoustic embedding they should represent and its change from one frame to the next. Every eighth update includes a waveform loss through the frozen decoder using the model's selected codes. Phoneme timing and codebook 0 follow the original renderer. Released candidate 05 remains available as the baseline. [Training objective](code/acoustic_code_fit.py) · [Inference path](code/voice.py)

The experiment samples 4,017 admitted training recordings in one American-English voice. Calibration compares four checkpoints on 60 free-running clauses. The selected checkpoint then generates the factual and confirmation panels with its own durations and code IDs. The training command resumes from the last 500-update checkpoint. Run both commands from the repository root with the local audio environment. [Calibration and development criteria](data/acoustic-code-fit.json)

```bash
python -m experiments.scaling.receptionist.code.acoustic_code_fit runs/receptionist-acoustic-codes-01/training
python -m experiments.scaling.receptionist.code.acoustic_code_review runs/receptionist-acoustic-codes-01
python -m experiments.scaling.receptionist.code.acoustic_code_review runs/receptionist-acoustic-codes-01 --replay
```

All 12,000 updates completed. Each saved checkpoint reduced Whisper word error on the 60 calibration clauses, and each increased median spectral error. The selection rule therefore retained candidate 05 and sent the step-9,000 checkpoint to development as a diagnostic. [Calibration curve and selection criteria](results/acoustic-code-fit-development.json)

| Free-running output | Candidate 05 | Step 9,000 |
| --- | ---: | ---: |
| Word error on 60 calibration clauses | 16.4% | 11.5% |
| Median aligned log-mel error on the same clauses | 4.46 dB | 4.68 dB |
| Exact transcripts on 51 factual replies | 49 | 49 |
| Median aligned log-mel error on the same factual replies | 2.95 dB | 3.27 dB |
| Word error on 128 development confirmations | 42.9% | 19.0% |
| Median aligned log-mel error on the same confirmations | 5.23 dB | 4.97 dB |
| Reference pitch direction on 12 qualified confirmation pairs | 4 | 7 |

Across the 180 distinct development lines checked, both voices generated identical output lengths and first-codebook sequences. The trained network changed 29,496 of 37,184 acoustic IDs. On “I can check the room number,” the spectral error moved from 4.28 to 4.32 dB. [Waveform measures and blinded panel fingerprint](results/acoustic-code-fit-development.json)

In the level-matched blind comparison, one listener preferred candidate 05 for both “I can check the room number” (1B) and “Please use room three eight six” (2A). They heard room 386 in both renditions. The listener gave an overall preference for each pair without a separate roughness rating. Candidate 05 remains the development voice. [Decoded panel and listener report](results/voice-review-05.json)

On the 51 factual replies with reference durations, exact acoustic-ID agreement fell from 25.5% to 24.0% across 1,569 frames per codebook. The fit reproduced more IDs for books 1 and 2 and fewer for each of books 3–7. Relative RMS error in the combined acoustic embedding improved from 0.434 to 0.416. These measures describe different properties of the same predictions. [Per-codebook counts and embedding error](results/acoustic-code-replay-development.json)

In 630 offline replays using 90 recorded English questions under seven handbook conditions, the two voices received identical source, version, evidence span and planned reply on every trial. Whisper transcribed the complete answer correctly under **both** handbook revisions for 78/90 questions with candidate 05 and 70/90 with the new voice. All 28 individual trials whose exact-sentence score changed involved “room” versus “ROM” or “RIM”, with the correct digits in both transcripts. Both voices audibly abstained on all 90 empty-handbook calls as scored by Whisper. [Matched replay scorecard](results/acoustic-code-replay-development.json) · [Per-utterance audio and transcripts](../../../runs/receptionist-acoustic-codes-01/interventions/traces.jsonl)

**Which acoustic codes matter together?** We split the seven books where the new fit's reference-ID agreement changed direction. On the same 51 factual lines, we held candidate 05's codebook 0 and the reference durations fixed. Median log-mel error was 2.63 dB with all seven acoustic codes predicted, 2.83 dB when replacing books 1–2 with reference IDs, 2.55 dB when replacing books 3–7, and 0.11 dB when replacing all seven. The later-group substitution was closer to the reference than the earlier-group substitution on 47/51 lines. Each later code encodes residual error left by preceding codes, so swapping one group can pair it with codes selected for a different residual. The joint result motivates evaluating later-book predictions conditioned on the model's own earlier selections. This panel measured spectral distance. Reproduce it with `python -m experiments.scaling.receptionist.code.codebook_texture runs/receptionist-codebook-acoustic-groups-01 --acoustic-groups` in a fresh output directory. [Per-utterance substitutions](results/codebook-acoustic-groups-development.json)

#### Training on the renderer's own acoustic choices

Both training arms start at candidate 05 and use the same 4,017 recordings, batch sampling, 344,512 trainable parameters and 12,000 updates. In the first arm, codebook 2 learns which symbol to choose after the *reference* codebook 1 selection. In the second arm, Mimi first takes the renderer's own choice for codebook 1. The target for codebook 2 is the centroid closest to the reference acoustic vector after subtracting that chosen centroid. The same operation applies to each subsequent book. Inference uses the same frozen quantizer for both arms. The training checkpoint includes optimizer and RNG state every 500 updates. [Experiment protocol](data/predicted-prefix-fit.json)

```bash
python -m experiments.scaling.receptionist.code.acoustic_code_fit runs/receptionist-predicted-prefix-01/training --predicted-prefix
python -m experiments.scaling.receptionist.code.acoustic_code_review runs/receptionist-predicted-prefix-01 --predicted-prefix
```

All four own-prefix checkpoints improved on candidate 05 for both calibration measures. The selection rule picked step 9,000. Both training arms below use exactly 9,000 updates. Whisper scored the free-running audio, and each spectral measurement uses the same utterance's frozen Mimi reconstruction.

| Development measure | Candidate 05 | Reference prefix | Renderer's own prefix |
| --- | ---: | ---: | ---: |
| Median spectral error on 60 calibration clauses | 4.46 dB | 4.68 dB | 4.27 dB |
| Word error on those clauses | 16.4% | 11.5% | 12.3% |
| Exact factual transcripts | 49/51 | 49/51 | 51/51 |
| Median spectral error on factual replies | 2.95 dB | 3.27 dB | 3.06 dB |
| Word error on 128 confirmations | 42.9% | 19.0% | 19.0% |
| Matching pitch direction on 12 qualified contrasts | 4/12 | 7/12 | 6/12 |

On the same 1,569 reference-timed frames per book, the new arm chose the closest centroid to the residual left by its preceding choices 33.4% of the time, versus 29.0% for the reference-prefix fit and 30.7% for candidate 05. Each arm faces its own residual. On free-running “I can check the room number,” spectral error fell from 4.28 to 3.66 dB relative to candidate 05. [Selected checkpoint and scorecard](results/predicted-prefix-fit-development.json) · [Rendered sentence](../../../runs/receptionist-predicted-prefix-01/development-pitch/49-statement.wav)

The new arm also produced an exact “I don't know.” On the 51 factual replies, 12 waveforms moved closer to the codec control than candidate 05 did. Across the full factual panel the median spectral error exceeded the prospective threshold, so candidate 05 stays active. Whisper recognized more of the new voice's factual utterances. Human preference for the new voice remains unmeasured. [Factual transcripts and waveform scores](../../../runs/receptionist-predicted-prefix-01/dev-009000/comparison.json)

#### Short factual voice calibration

The panel contains 48 new sentences in six forms, split equally between opening times, closing times and room numbers. All literals come from the training value inventory. Each sentence was absent from all four voice training sets. The local American-English teacher supplies the reference waveforms with 0.5 seconds of trailing silence. Both renderers generate their own durations and eight Mimi code IDs. Scoring uses local Whisper and compares each waveform with the same reference after frozen Mimi reconstruction. [Scripts and evaluation design](data/short-fact-voice.json) · [Admitted recordings](../../../datasets/receptionist-v1/meridiem-v2/calibration-short-facts.jsonl)

Run the first command in the local Kokoro teacher environment and the second in the Mimi/PyTorch environment.

```bash
python -m experiments.scaling.receptionist.code.short_fact_voice data
python -m experiments.scaling.receptionist.code.short_fact_voice compare
```

| Measure on 48 short lines | Frozen Mimi reconstruction of teacher | Candidate 05 | Step 9,000 using its own preceding codes |
| --- | ---: | ---: | ---: |
| Exact Whisper transcript | 46/48 | 11/48 | 17/48 |
| Correct numeric token sequence including meridiem | 48/48 | 45/48 | 46/48 |
| Word error rate | 0.5% | 19.5% | 16.0% |
| Median aligned spectral error against codec reference | 0.00 dB | 4.43 dB | 4.38 dB |

The newer renderer moved closer to the reference on 30/48 lines. Whisper recovered every opening and closing time from this renderer, and 14/16 room numbers. The surrounding words were harder. For “The time we close is eight a.m.” Whisper transcribed the codec control correctly and heard “A tiny closet 8am” from Fluffy. These calibration results measure intelligibility and spectral distance. Human preference for this checkpoint is still open. Candidate 05 remains the active voice. [Scores by field and WAV provenance](results/short-fact-voice-calibration.json)

#### Training the words around times and room numbers

The renderer continues from the own-prefix 9,000-step checkpoint. Each of 12,000 updates samples four of 720 new short factual utterances and four examples from the existing curricula. The model learns phone durations, continuous frame representations and discrete Mimi choices. Frames before the time or room number receive additional weight. Frozen Mimi decodes the prediction for a spectral loss every eighth update. Training uses a single American-English speaker and contains no handbook-specific assignments. [Registered training and selection criteria](data/carrier-voice.json) · [Data manifests](../../../datasets/receptionist-v1/README.md#short-replies-used-for-voice-training)

Run the data command in the local teacher environment, then use the Mimi/PyTorch environment for fitting and review. The fit saves optimizer and RNG state every 500 steps. The review selects among four checkpoints on the original 48 sentences before scoring the nine new sentence forms.

```bash
python -m experiments.scaling.receptionist.code.carrier_data
python -m experiments.scaling.receptionist.code.carrier_fit runs/receptionist-carrier-voice-01
python -m experiments.scaling.receptionist.code.carrier_review runs/receptionist-carrier-voice-01
```

Each of the four checkpoints preserved the numeric sequence on all 48 calibration replies. Their exact sentence counts were 36, 39, 42 and 40 at 3k, 6k, 9k and 12k steps. Step 9,000 had the lowest calibration word error. We then evaluated the selected voice on 54 fresh utterances using previously unseen forms and development-partition values.

| Whisper on 54 fresh utterances | Candidate 05 | Starting voice | Selected voice | Teacher reconstructed by Mimi |
| --- | ---: | ---: | ---: | ---: |
| Complete sentence correct | 5 | 11 | 42 | 53 |
| Numeric sequence including meridiem correct | 39 | 45 | 51 | 54 |
| Word error rate | 26.7% | 21.0% | 2.3% | 0.2% |
| Median aligned spectral error to codec control | 5.55 dB | 5.30 dB | 3.97 dB | 0.00 dB |

Whisper recovered all 18 room numbers and 18 closing times in the selected voice. For two opening times it dropped the ten-minute component. For the third mismatch Whisper wrote “6 o' 5 pm” for 6:05 p.m., which the registered scorer counts as an error. Supplying teacher durations on the original calibration set changed exact transcripts from 17/48 to 19/48 for the starting voice and from 42/48 to 38/48 for the selected voice. Both teacher-timed voices preserved all 48 values.

On the 51 familiar factual replies, the selected voice scored 48 exact sentences against the required 49. Whisper heard “ROM” for “room” twice and “3 at sex” for room 386. The renderer spoke the trained abstention correctly. Across 128 statement and question recordings, word error fell from candidate 05’s 42.9% to 8.7%, but the selected voice matched the target pitch direction on only 2 of 12 qualified pairs, compared with 4 for candidate 05. The original rough line moved closer to its reference spectrally, from 4.28 to 3.47 dB. The listening criteria were missed. Perceived roughness of this checkpoint remains unmeasured. [Scorecard, individual gates and weight fingerprints](results/carrier-voice-development.json)

We then replayed the three canonical transcription misses and the three fresh numeric mismatches with controlled code substitutions. On room 386, the free waveform, the teacher-timed version and the version with reference codebook 0 all transcribed as “3 at sex.” With the same teacher timing and Fluffy’s codebook 0, replacing acoustic codebooks 1–7 restored “Room 386.” On the 5:10 p.m. example, supplying reference durations alone restored the ten-minute component. Whisper wrote “ROM 276” even for the all-reference control. These six deliberately selected failures help distinguish transcription, timing and acoustic-choice effects. They do not estimate their prevalence. Reproduce this audit with `python -m experiments.scaling.receptionist.code.carrier_errors runs/receptionist-carrier-voice-01`. [All six cases, waveforms and transcripts](results/carrier-voice-error-audit.json)

In a full-system replay, the selected renderer handled the same 90 English recordings in seven handbook conditions. All 630 trials reproduced candidate 05’s retrieval choices, evidence and intended reply. Under Whisper scoring the new voice gained eight utterances and lost ten. Of the 90 recording pairs with a current and revised handbook, 74 spoke both expected replies, compared with 78 for candidate 05. All 90 empty-handbook trials produced a recognizable abstention. Run `python -m experiments.scaling.receptionist.code.carrier_review runs/receptionist-carrier-voice-01 --replay` to verify the comparison. [Matched replay and component fingerprints](results/carrier-voice-replay-development.json)

#### Paired intonation and factual pronunciation

This fit continues from the 9,000-step short-reply checkpoint. Every update includes two recordings of the same words as a statement and a question, a canonical room direction, a time with a nonzero minute, and two short factual phrasings. The literal portion of each factual target receives extra acoustic supervision. Every fourth update the frozen Mimi decoder renders an informative pair. The loss compares terminal pitch movement in its two waveforms with the measured reference contrast. The run samples both rising and falling contrasts. The renderer receives no reference waveform at inference. [Training and selection protocol](data/paired-carrier.json) · [Waveform loss and trainer](code/paired_voice.py)

Use the local teacher environment for the first command and the PyTorch environment for the rest. Four snapshots enter selection on 48 calibration replies and 16 informative pitch pairs. The six new sentence forms in the 36-utterance transfer panel use development-partition values.

```bash
python -m experiments.scaling.receptionist.code.carrier_data --paired-transfer
python -m experiments.scaling.receptionist.code.paired_voice runs/receptionist-paired-carrier-01
python -m experiments.scaling.receptionist.code.paired_review runs/receptionist-paired-carrier-01
```

All 12,000 updates completed. Step 9,000 was the only snapshot meeting all calibration criteria. It matched 11/16 informative pitch directions and preserved all 48 numeric sequences. The selected renderer then matched 6/12 pitch directions on development, up from 2/12 at initialization and 4/12 for candidate 05. Median absolute pitch-contrast error moved from 2.82 to 2.88 semitones versus the starting renderer. Whisper word error on 128 confirmation utterances fell from 8.7% to 7.1%.

| Free-running development result | Candidate 05 | Starting short-reply voice | Paired fit |
| --- | ---: | ---: | ---: |
| Complete sentences on the 54 previously reviewed replies | 5 | 42 | 44 |
| Correct numeric sequences on those replies | 39 | 51 | 52 |
| Complete sentences on 36 new replies | 8 | 29 | 28 |
| Correct numeric sequences on the new replies | 26 | 34 | 34 |
| Exact transcripts on 51 canonical replies | 49 | 48 | 48 |

Frozen Mimi reconstruction of the teacher scored 33/36 complete new sentences and all 36 values. The paired fit spoke “I don’t know” correctly. On the canonical room directions, Whisper twice rendered “room” as “ROM” and again missed room 386. The 48 canonical transcripts fell short of 49 and the new transfer panel fell one exact sentence short of the starting renderer. Candidate 05 stays active. Human preference for this voice remains unmeasured. [Scorecard, calibration curve and decision](results/paired-carrier-development.json)

A controlled waveform test recovered the exact teacher durations and exchanged groups of Mimi codes on the 24 utterances making up the 12 informative development contrasts. With free timing Fluffy matched 6/12 pitch directions. At fixed reference timing the predictions matched 5/12. Supplying only codebook 0 raised this to 6/12, supplying only books 1–2 gave 6/12, and supplying only books 3–7 gave 8/12. With Fluffy’s codebook 0 and all seven reference acoustic codes, the count rose to 12/12 and median contrast error fell to 0.26 semitones. This measures pitch direction on the selected pairs. The listener has not evaluated this checkpoint’s voice texture. Reproduce with `python -m experiments.scaling.receptionist.code.paired_pitch_probe runs/receptionist-paired-carrier-01` in an environment with both the local teacher and Mimi dependencies. [Per-utterance controlled audio and pitch measurements](results/paired-carrier-pitch-audit.json)

In the 630-trial handbook replay, the paired voice reproduced candidate 05’s retrieval decisions, evidence spans and intended replies. It spoke recognizable abstentions on all 90 empty-handbook calls. It gained eight spoken transcripts and lost 13. Of 90 requests tested with both the current handbook and its revision, it spoke both answers correctly on 73, compared with 78 for candidate 05. [Matched full-system replay](results/paired-carrier-replay-development.json)

#### Acoustic loss and evidence-selection follow-ups

The acoustic comparison varies code and waveform supervision under the same architecture. The reader comparison follows a written span through the response formatter and actual spoken output, then tests where sentence selection fails on new handbook editions. [Acoustic loss study](voice-loss-balance.md) · [Evidence and spoken abstention study](sentence-selection.md)

#### Within-frame acoustic prediction

This trial asks whether a learned decoder benefits from knowing which residual Mimi symbol it just chose. Two 320,960-parameter heads start with identical weights on the same paired-voice renderer and see identical minibatches for 12,000 updates each. Both receive a frozen speech frame, the predicted first code and the acoustic stage index. Both subtract each selected centroid before quantizing the next stage. The conditioned head also passes that centroid to its recurrent state. The control receives zero in that input after the first stage. All seven outputs use the model's own discrete choices at inference. [Architecture](code/codec_depth.py) · [Training design and decision criteria](data/depth-voice.json)

In the teacher environment, generate the six reserved transfer forms with `python -m experiments.scaling.receptionist.code.carrier_data --depth-transfer`. With the local speech training environment and prior paired-voice assets, run the following from the repository root.

```bash
run=runs/receptionist-depth-01
python -m experiments.scaling.receptionist.code.depth_fit "$run"
for step in 0 3000 6000 9000 12000; do
    python -m experiments.scaling.receptionist.code.depth_curve "$run" "$step"
done
for action in parent blind conditioned replay summary; do
    python -m experiments.scaling.receptionist.code.depth_review "$run" "$action"
done
```

The trainer saves optimizer state every 500 updates. Assessment uses the predetermined final checkpoints. Development includes free-running words, factual values, pitch on matched question/statement pairs, and the distance from each generated waveform to its frozen codec control. Calibration additionally measures symbol prediction with reference durations. The handbook replay uses 90 recorded callers and seven corpus conditions per caller. [Scoring and rollout checks](code/depth_review.py) · [Transfer recordings](../../../datasets/receptionist-v1/meridiem-v2/development-depth-carriers.jsonl)

Before training, the new quantizer matched native Mimi on all 29,729 acoustic decisions across 128 aligned calibration utterances. The conditioned head's cross-entropy on that panel fell from 5.68 at initialization to 4.76, 4.71, 4.68 and 4.67 at the four snapshots. The control finished at 4.70. Each rollout computes its later target from its own preceding choices, so trajectories can change the classification task. Agreement with the original recording's discrete codes moved from 27.2% for the starting voice to 8.6% for the conditioned head. Free-running waveforms and the listening decision are assessed separately.

| Development measure | Starting voice | Control head | Conditioned head |
| --- | ---: | ---: | ---: |
| Complete Whisper transcripts on 36 new short replies | 34 | 31 | 35 |
| Correct numeric sequences on those replies | 36 | 36 | 36 |
| Median aligned spectral error on those replies, dB | 3.58 | 3.60 | 3.86 |
| Complete transcripts on the earlier 36 replies | 28 | 32 | 30 |
| Exact transcripts on 51 canonical replies | 48 | 48 | 48 |
| Correct question/statement pitch directions out of 12 | 6 | 6 | 3 |
| Spectral error on “I can check the room number”, dB | 3.57 | 3.63 | 3.61 |

Supplying the reference phoneme durations reduced the fresh-set median spectral error to 3.09, 3.12 and 3.50 dB respectively. The conditioned head's spectral disadvantage persisted under matched timing. On free-running confirmations it reproduced one of seven rising contrasts and two of five falling contrasts. It missed the predefined pitch and spectral criteria for a listening comparison. The earlier human choice of candidate 05 on both reviewed clips applies to the earlier acoustic-projection experiment.

Across 216 distinct utterances, all three renderers produced the same lengths and identical codebook 0 on every one of 7,249 frames. The conditioned head improved spectral error on 8/36 fresh sentences relative to its starting voice. Its predicted acoustic symbol was the nearest centroid to the remaining teacher residual on 31.5% of canonical development decisions under reference timing. The control scored 29.1% and the starting voice scored 36.9%. [Calibration curves, waveform comparisons and code checks](results/depth-voice-development.json)

The conditioned head preserved the upstream request, candidate list, source, revision, evidence and planned response on all 630 matched calls. Whisper matched both complete answers across the two handbook revisions for 81/90 requests, versus 73 for the starting voice and 78 for active candidate 05. Counting only the spoken numeric value and meridiem on both revisions gave 83, 83 and 84 respectively. All 90 empty-handbook calls produced an audible abstention. Candidate 05 stays active. A prospective comparison can vary the code-classification and decoded-waveform loss weights while holding the decoder and training audio fixed. [Paired handbook replay](results/depth-voice-replay.json) · [Two-clip listening verdict on the earlier projection](results/voice-review-05.json)

### Evidence support after deleting a single fact

Each fictional handbook contains current and superseded rules. A specified weekday entry replaces the entire default, so removing one field makes that field unknown. Each evaluation question has three handbook variants. One retains the original entry, one deletes the requested field, and one deletes a different field from that same entry. Both deletion arms retain the obsolete edition and all other sentences. A triplet passes only if the reader chooses the exact span on both supported versions and abstains on the missing fact. The text-side check supplies the correct weekday and field. A separate replay starts from recorded spoken questions. [Handbook recipe and cutoffs](data/support-deletion.json) · [Deletion and span remapping](code/support_deletion.py)

The control fits one threshold on the frozen listwise reader’s margin over its null output. The learned arm freezes the same ranking and span heads. It trains only a correction to the null score on 384 distinct handbook triplets. Calibration and development contain a separate 48 and 96 handbooks respectively. The live reader can compute its correction from retrieved representations and the requested day and field. The optimizer uses labels for support and has no access to operational handbook facts.

```bash
python -m experiments.scaling.receptionist.code.support_deletion runs/receptionist-support-deletion-01 --fit-data
python -m experiments.scaling.receptionist.code.support_deletion runs/receptionist-support-deletion-01
python -m experiments.scaling.receptionist.code.support_fit runs/receptionist-support-deletion-01
python -m experiments.scaling.receptionist.code.support_fit runs/receptionist-support-deletion-01 --replay
```

The support fit completed 5,000 updates to 127,187 parameters. Calibration selected step 1,500. On 96 new handbooks, the learned head passed 36 complete triplets. It gained 22 triplets and lost 12 relative to the frozen reader. It also refused 60 of 192 supported requests, up from 41. All three arms used identical written-sentence rankings and extraction weights.

| Outcome on 96 fresh handbooks with known day and field | Frozen reader | Fitted scalar threshold | Learned support head |
| --- | ---: | ---: | ---: |
| Exact span with intact evidence | 63 | 27 | 53 |
| Abstained after requested fact was deleted | 49 | 88 | 76 |
| Exact span after a different fact was deleted | 68 | 48 | 67 |
| All three correct for the same question | 26 | 22 | 36 |

The scalar threshold selected on other handbooks raised false refusals from 41 to 107. A learned correction responded more selectively to deletion, although 20 of the 96 deletions still produced an unsupported span. [Matched scalar control](results/support-deletion-control.json) · [Support fit, frozen components and calibration curve](results/support-deletion-fit.json)

The spoken deletion panel used 24 recorded requests, eight per field. Each caller asked the same question in three independent sessions with identical catalogue metadata. All 72 calls retrieved the expected source and version in both systems. The learned head raised spoken abstentions on the 24 requested-field deletions from 18 to 19 and reduced correctly spoken supported answers from 39/48 to 35/48. Fully correct spoken triplets fell from 15/24 to 12/24. The native reader returned a null span on 11 deletions but spoke an abstention on 18, because the response path can also reject an unusable extracted span. This distinction explains part of the gap between text and speech scores. Reproduce the matched deletion replay with `python -m experiments.scaling.receptionist.code.support_audio runs/receptionist-support-deletion-01`. [Spoken outcomes and trace fingerprints](results/support-deletion-spoken.json)

On the earlier 96-call interleaved-revision replay, both readers spoke 27/64 correct supported answers and 32/32 abstentions on missing requests. Of 32 supported questions presented under both revisions, the count with both spoken answers correct moved from 12 to 11. Candidate 05 remains the active bundle. [Matched revision replay](results/support-deletion-replay.json)
