# Teaching the receptionist to say any minute

The previous voice fit spoke 47 of 48 two-clause schedules correctly on a five-minute grid. When a READ supplied a previously untrained minute such as 18:16, it could select the right evidence span and still say the wrong time. This study changes the acoustic training data while keeping the speech and text context sizes, listener, retrieval, reader and Mimi codec fixed. [Starting checkpoint and source-to-speech diagnosis](schedule-voice.md)

## Training comparison

Four continuations start from the same 5,000-update separate-clause checkpoint. Each trains the same 3,521,474 acoustic-renderer parameters for 8,000 AdamW updates with the same seed, learning-rate schedule and 24 recordings per update. Eight slots rehearse familiar replies, including abstention. The other two groups of eight vary independently.

| Arm | Clock examples | Remaining rehearsal examples |
|---|---|---|
| Grid | Previous five-minute grid | Familiar replies |
| Minutes | All 60 minutes | Familiar replies |
| Language | Previous five-minute grid | Longer English phrases and paired questions and statements |
| Combined | All 60 minutes | Longer English phrases and paired questions and statements |

The all-minute curriculum contains 480 isolated opening or closing sentences, covering 240 whole clock values and both meridiems. Kokoro produces one American-English voice, `af_heart`, with 20.72 minutes of aligned audio and 500 ms of additional silence per recording. Each example teaches pronunciation independently of the site, weekday or handbook that could supply the value. The training inventory excludes the earlier off-grid comparison clocks and six edited READ values. The conversational sampler removes exact development-confirmation wording, including terminal punctuation variants. Equal update and sample counts allow sequence lengths to differ. [Data selection](code/minute_curriculum_data.py) · [Checkpointed trainer](code/minute_curriculum_fit.py)

The original clock pool covers 107 training times from 07:00 through 18:55 on a five-minute grid. The broader pool also samples overnight hours and contains more distinct examples. A difference between the two arms measures the effect of that whole curriculum. This single-seed design cannot separate the effects of minute coverage, hour coverage and inventory size.

## Evaluation

All arms render opening and closing clauses separately with their own phoneme timing and codec predictions. Local Whisper small.en transcribes streamed Mimi output. Score both the full sentence and the ordered values including a.m. or p.m. Compare 52 fresh single clocks from 52 minute classes with the clean teacher and its Mimi reconstruction. The other eight classes have no additional eligible development value after exclusions. The fresh sentences occur in none of the 12 training manifests checked.

The retained comparisons cover 48 two-clause schedules, 51 isolated factual replies, the trained abstention, 48 schedules with controlled minute changes, and 144 conversational confirmations. Measure terminal pitch on the 14 question/statement pairs whose references have a reproducible contrast. For a system check, use the combined voice on 42 recorded telephone callers across five handbook editions, then follow six edited closing spans through browser playout. The office branch identity is supplied. Check spoken values, source and revision, field selection, missing-evidence abstention and missed playout frames separately. A claim about naturalness or digital croak requires listening to generated speech. [Evaluator](code/minute_curriculum_eval.py) · [Caller protocol](code/schedule_voice_calls.py)

## Results

All four runs reached their fixed 8,000-update endpoint. Whisper recovered all 52 fresh clock sentences from both the clean teacher and its streaming Mimi reconstruction. The starting voice passed 44/52. The table reports correct values on free-running speech. On a two-clause schedule, both times and both meridiems have to match in order. The controlled minute panel contains 12 schedules per column.

| Voice | Fresh single clock /52 | Familiar two-clause /48 | Familiar single value /51 | Five-minute control /12 | Below ten /12 | Teens /12 | Compound minute /12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Starting voice | 44 | 47 | 51 | 12 | 7 | 6 | 10 |
| Grid | 40 | 47 | 50 | 12 | 6 | 10 | 9 |
| Minutes | 51 | 46 | 51 | 11 | 8 | 12 | 12 |
| Language | 44 | 47 | 51 | 12 | 8 | 10 | 11 |
| Combined | 51 | 47 | 51 | 12 | 10 | 12 | 11 |

The broader clock pool improved fresh-time accuracy in both rehearsal conditions. Under the fixed scorer, the minutes-only miss was “801 a.m.” for 8:01 a.m. The combined miss was “6 and 5 a.m.” for 6:05 a.m. We kept both original scores. On 51 familiar replies the combined voice produced the correct value on every reply and the entire sentence on 49. All four voices produced a recognizable “I don't know” for the trained abstention phrase. [Starting voice](results/minute-curriculum-clocks-start.json) · [Clean and Mimi](results/minute-curriculum-clocks-controls.json) · [Combined transcripts](results/minute-curriculum-clocks-combined.json) · [Controlled minute comparisons](results/schedule-voice-minutes-combined.json)

| Voice | Exact confirmation /144 | Word error | Correct terminal pitch direction /14 | Median absolute pitch-contrast error |
|---|---:|---:|---:|---:|
| Starting voice | 18 | 40.4% | 10 | 2.00 semitones |
| Grid | 7 | 59.6% | 6 | 3.60 semitones |
| Minutes | 5 | 58.4% | 11 | 1.45 semitones |
| Language | 70 | 17.5% | 5 | 2.94 semitones |
| Combined | 71 | 19.4% | 4 | 3.41 semitones |

At full minute coverage, conversational rehearsal raised exact confirmations from 5 to 71. It also reduced agreement on the direction of the terminal pitch contrast from 11 to 4 pairs. The combined voice reproduced the fresh clocks' sustained speech duration closely (median ratio 0.994), with median pitch-contour correlation 0.585. These results distinguish intelligibility, pace and intonation. Keep candidate 05 as the live voice. A new level-matched listen compares it with the combined checkpoint on two familiar roughness probes and one fresh clock. [Matched results](results/minute-curriculum-comparison.json) · [Starting-voice confirmations](results/schedule-voice-transfer-separate.json) · [Local listening panel](../../../runs/receptionist-minute-curriculum-01/listen)

Across 210 complete recorded-call replays, candidate 05 and the combined voice received the same grounded plan for every edition. The same 20/42 callers passed all five handbook conditions with both voices. Nineteen also made exactly one timely lookup in every edition. The combined voice produced an audible abstention on 42/42 empty handbooks. These tests exercise the existing retrieval and field reasoning with the office identity supplied. Improvement on isolated minute pronunciation did not increase the number of successful callers on this panel. [Caller results](results/schedule-voice-calls-combined.json) · [Paired trace comparison](results/minute-curriculum-comparison.json)

In a Chromium session, the same recorded question followed six closing-time revisions and an empty handbook. The combined voice received the correct revision and exact spans on all six supported turns. Whisper recovered both times from browser playout on five. For 18:17 the plan contained “six seventeen p.m.” and the playback transcript ended “6 7 a.m.” The empty directory elicited “I don't know.” The browser captured 909 contiguous frames with zero missing microphone samples, zero missed playout slots and zero compute ticks above 80 ms. This is one paced replay with a recognized caller. [Browser trace and transcripts](results/minute-curriculum-browser-combined.json)

## Reproduce

Run from the repository root in the local speech environment described in the [preceding study](schedule-voice.md#reproduce). The fit resumes from a checkpoint every 500 updates. Each arm exports its final voice to `runs/receptionist-minute-curriculum-01/<arm>/voice.pt`.

```bash
pkg=experiments.scaling.receptionist.code
run=runs/receptionist-minute-curriculum-01
for split in train-minute-{opening,closing}-{am,pm} development-minute-coverage; do
  python -m "$pkg.minute_curriculum_data" "$split" || exit 1
done
for part in encode-minutes encode-language grid minutes language combined; do
  python -m "$pkg.minute_curriculum_fit" "$run" "$part" || exit 1
done
for arm in start controls grid minutes language combined; do
  python -m "$pkg.minute_curriculum_eval" "$run" "$arm" clocks || exit 1
done
for arm in grid minutes language combined; do
  for part in offgrid confirmations; do
    python -m "$pkg.minute_curriculum_eval" "$run" "$arm" "$part" || exit 1
  done
done
python -m "$pkg.minute_curriculum_eval" "$run" combined calls
python -m "$pkg.minute_curriculum_eval" "$run" combined browser
python -m "$pkg.minute_curriculum_review" "$run" compare
python -m "$pkg.minute_curriculum_review" "$run" listen
```
