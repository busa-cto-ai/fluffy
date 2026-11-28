# Rendering a complete spoken schedule

Fluffy can retrieve two correct times and still produce an ambiguous closing sentence. The current receptionist prepares an opening clause and a closing clause independently, concatenates the eight Mimi code streams along time, and decodes them continuously. This study asks whether the same voice can learn to plan the timing and acoustics of the complete answer. The speech and evidence context limits remain fixed. [Earlier intervention on the closing waveform](recorded-fields.md#what-the-voice-actually-said)

## Matched training

The two fits start from the same candidate 05 weights. Each update draws eight ordered clock pairs and eight isolated rehearsal sentences. Both fits see the same clocks, room numbers, words, draws and number of optimizer updates. The separate-clause control uses two isolated references for each selected pair. The whole-utterance fit hears one continuous rendition of both times. This changes the teacher prosody, boundary tokens, sequence lengths and attention available at that boundary. The unit of comparison is a complete training example for one two-field request. Equal update counts give different numbers of sequences and acoustic frames.

The 384 training pairs use 107 training-only times and contain 29.97 minutes of teacher audio before the added silence. Each opening precedes its closing time. The 48 development pairs use 13 other times. Three pairs revisit the earlier acoustic diagnosis. The other 45 pairs are reported separately. The teacher speaks American English in the same Kokoro `af_heart` voice with the same pronunciation lexicon. Every reference has a 500 ms silent tail. The renderer receives pronunciation targets without a site, weekday, document or deployed schedule. [Training design](code/schedule_voice_data.py) · [Training audio manifest](../../../datasets/receptionist-v1/meridiem-v2/train-schedule-voice.jsonl) · [Development audio manifest](../../../datasets/receptionist-v1/meridiem-v2/development-schedule-voice.jsonl)

Training uses the existing phoneme and acoustic Transformers, duration loss, normalized Mimi latent loss and first-codebook auxiliary classification loss. Both fits run for 5,000 AdamW updates and write the model, optimizer and RNG states every 500. Evaluation uses the fixed last step. Mimi and the retrieval and reasoning paths remain frozen. [Trainer](code/schedule_voice_fit.py) · [Renderer and objective](code/voice.py)

## Measurements

For each of three weight sets, the evaluator renders the same 48 schedules both ways. It decodes every output one 80 ms frame at a time through Mimi. Whisper transcribes the waveform. The two-time value score checks the spoken numbers and meridiems in order. The full-sentence score also checks the other words. A transcription of “6 or 5” fails the 6:05 check. Continuous teacher speech and its streaming Mimi reconstruction provide controls. We measure 51 isolated single-field replies and the trained abstention for retention. The prosody measures are active duration, pitch-contour correlation and pitch offset against the continuous teacher reference. Time-aligned log-mel error measures spectral similarity. Human preference requires a blind listen. [Evaluator](code/schedule_voice_eval.py)

One question from each of 42 human telephone callers also runs through the complete listener, SEARCH, READ, span selection and speech path. Each caller gets an independently generated development handbook, a revision of both times, two single-field withdrawals and an empty directory. The supplied office identity resolves “my local branch.” The listener still selects which fields to request. This replay waits for retrieval to finish. On the real browser clock, a previously recognized caller repeats the same question through five handbook changes, including the known 6:05 example. [Caller protocol](code/schedule_voice_calls.py) · [Browser protocol](code/schedule_voice_browser.py)

For transfer outside schedules, all three voices speak 144 previously prepared confirmation utterances, forming 72 statement/question pairs. We score complete transcripts and terminal pitch movement on pairs whose clean and Mimi references agree on a change of at least one semitone. This panel received no training updates in either arm. [Transfer protocol](code/schedule_voice_transfer.py) · [Confirmation inventory](../../../datasets/receptionist-v1/meridiem-v2/development-confirmation-contours.jsonl)

## Results

All 48 continuous reference recordings and all 48 streaming Mimi reconstructions had exact Whisper transcripts. Both owned fits completed the fixed 5,000 updates, each training the same 3,521,474 renderer parameters. Each table row uses the same 48 time pairs. [Reference controls](results/schedule-voice-eval-controls.json) · [Separate-clause fit](results/schedule-voice-fit-separate.json) · [Continuous-speech fit](results/schedule-voice-fit-together.json)

| Voice training | Inference | Exact sentence /48 | Both values /48 | Median active duration relative to teacher | Median pitch-contour correlation |
|---|---|---:|---:|---:|---:|
| Candidate 05 | Separate clauses | 45 | 45 | 1.126 | 0.425 |
| Candidate 05 | Whole answer | 8 | 25 | 0.930 | 0.477 |
| Continue on separate clauses | Separate clauses | 47 | 47 | 1.145 | 0.405 |
| Continue on separate clauses | Whole answer | 18 | 37 | 0.927 | 0.440 |
| Train on whole answers | Separate clauses | 45 | 45 | 1.134 | 0.421 |
| Train on whole answers | Whole answer | 44 | 44 | 0.993 | 0.524 |

Continuous training recovered 44 exact full answers at one-pass inference, including 42/45 pairs outside the three earlier anchors. On schedules closing at 6:05 p.m. it recovered 2/6. It spoke the values in all 42 remaining schedules correctly. The matched separate-clause fit at separate inference recovered 5/6 and 42/42 respectively. On 51 isolated single-field replies, Whisper recovered all factual values from candidate 05 and the separate fit, and 49 from the whole fit. All three gave the trained abstention. Each development time appears in multiple recordings. [Candidate 05](results/schedule-voice-eval-parent.json) · [Separate training](results/schedule-voice-eval-separate.json) · [Whole-answer training](results/schedule-voice-eval-together.json)

The table measures pitch and duration between the first and last sustained speech windows. An isolated leading decoder transient can cross the old single-sample onset threshold. For Mimi reconstruction versus clean speech, the old measure reported a median duration ratio of 1.080 and pitch correlation of 0.304. Requiring 30 ms of sustained activity gave 1.000 and 0.680. This diagnostic leaves the listening WAVs and transcriptions intact. It supports faster pacing in the whole-answer fit. Perceived roughness and sentence naturalness still need listener judgment. The level-matched blind panel contains the earlier 6:05 sentence and two additional schedule pairs chosen by a fixed seed. [Paired measures and onset rule](results/schedule-voice-comparison.json) · [Listening panel generator](code/schedule_voice_review.py)

Broader utterance quality remains weak. Exact transcripts for 144 confirmations were 21 for candidate 05, 18 for the separate fit and 21 for the whole fit. Word error rates were 34.9%, 40.4% and 43.2%. They matched the reference direction of the statement/question pitch contrast on 7, 10 and 8 of 14 qualified pairs, respectively. Ten of those reference contrasts rose. [Candidate 05 transfer](results/schedule-voice-transfer-parent.json) · [Separate fit](results/schedule-voice-transfer-separate.json) · [Whole fit](results/schedule-voice-transfer-together.json)

## Retrieval through playout

The 42 callers encountered 50 distinct supported timetables across 210 editions. Changing the renderer preserved the field, source, revision, spans and planned answer on all 210 comparisons. Candidate 05 passed every edition for 20/42 callers and the whole-answer fit passed for 17/42. Three callers lost a complete pass and none gained one. Both produced an audible abstention on all 42 empty handbooks. When an edition withdrew a single field, callers sometimes got a single time because the listener had requested only that field. Both voices abstained on both withdrawals for 21/42 callers. [Parent replays](results/schedule-voice-calls-parent.json) · [Whole-answer replays](results/schedule-voice-calls-together.json) · [Matched plans](results/schedule-voice-comparison.json)

On the real browser clock, both voices correctly played the revised full timetable and abstained on each of the two withdrawals and the empty directory. Both missed the strict transcript check for the initial 6:05 closing time. Each played 651 frames with contiguous capture and zero missed playout slots. Two compute ticks exceeded 80 ms for the parent and one for the whole-answer fit. The office scope and caller recording were identical. Candidate 05 remains the active voice. [Parent browser capture](results/schedule-voice-browser-parent.json) · [Whole-answer browser capture](results/schedule-voice-browser-together.json)

## Minute values outside the training grid

The original speech curriculum sampled times at five-minute intervals. The time formatter accepts any minute from 00 to 59, but the saved lexicon lacked *thirteen, fourteen, sixteen, seventeen, eighteen* and *nineteen*. A valid READ could therefore raise a pronunciation lookup error before generating audio. The fallback supplies the phone IDs from the existing local Kokoro US-English tokenizer for exactly those six words and defers to every pronunciation present in a checkpoint. A regression test exercises opening and closing phrases for all 1,440 times of day. The speech weights received no training on these new examples. [Pronunciation lookup](code/teacher.py) · [Clock coverage tests](code/test_schedule_voice.py)

The exploratory comparison groups 48 additional recordings into 12 matched sets. Within each set the opening and closing hour stay fixed. The closing minute is a development five-minute control, a new minute below ten, a teen, or a two-word minute such as forty-three. All 36 new values fall outside the five-minute grid. Clean and Mimi control transcripts each passed 47/48. Both lost the same 7:01 rendering, which Whisper spelled “7 o.1.” The scorer retains that miss. [Paired scripts and recording hashes](../../../datasets/receptionist-v1/meridiem-v2/development-schedule-minutes.jsonl) · [Reference results](results/schedule-voice-minutes-controls.json)

| Correct spoken values /12 in each group | Five-minute control | Below ten | Teens | Two-word minutes |
|---|---:|---:|---:|---:|
| Candidate 05, separate clauses | 12 | 8 | 8 | 11 |
| Continued separate fit, separate clauses | 12 | 7 | 6 | 10 |
| Whole-answer fit, whole answer | 10 | 7 | 10 | 9 |

The strongest in-grid fit therefore transferred unevenly to ordinary off-grid times. Before any voice promotion, broaden training to cover every minute pattern using training-only whole values. Rehearse general confirmations alongside schedules and retain these recordings for evaluation. [Candidate 05](results/schedule-voice-minutes-parent.json) · [Separate fit](results/schedule-voice-minutes-separate.json) · [Whole fit](results/schedule-voice-minutes-together.json)

One recognized caller also asked the same question against six revised READs with these formerly missing words and an empty handbook. All three renderers ran to completion, selected all six correct source revisions and closing spans, and played an abstention for the empty directory. Both audible values passed the transcription check on 3/6 revisions for candidate 05, 2/6 for the separate fit and 2/6 for the whole fit. For example, the whole fit selected 18:16 correctly and Whisper heard “6.60 p.m.” Adding a pronunciation entry restores reachability. Accurate acoustic realization needs training and listening on the full minute range. [Source-to-audio traces](results/schedule-voice-read-minutes.json)

## Reproduce

Use the existing laptop speech environment, local teacher dependencies, frozen candidate 05 and [telephone listener assets](telephone-listener.md#reproduce). The two render commands create or verify admitted English media under `work/receptionist/speech-meridiem-v2/`. The training checkpoint, utterance WAVs and browser trace stay under the run directory.

```bash
pkg=experiments.scaling.receptionist.code
run=runs/receptionist-schedule-voice-01
python -m "$pkg.schedule_voice_data" train
python -m "$pkg.schedule_voice_data" development
python -m "$pkg.schedule_voice_fit" "$run" prepare
for arm in separate together; do python -m "$pkg.schedule_voice_fit" "$run" "$arm"; done
for arm in parent controls separate together; do python -m "$pkg.schedule_voice_eval" "$run" "$arm"; done
for arm in parent separate together; do python -m "$pkg.schedule_voice_transfer" "$run" "$arm"; done
for arm in parent together; do python -m "$pkg.schedule_voice_calls" "$run" "$arm"; done
for arm in parent together; do python -m "$pkg.schedule_voice_browser" "$run" "$arm"; done
python -m "$pkg.schedule_voice_review" "$run"
for part in prepare controls parent separate together; do python -m "$pkg.schedule_voice_minutes" "$run" "$part"; done
python -m "$pkg.schedule_voice_read_minutes" "$run"
```
