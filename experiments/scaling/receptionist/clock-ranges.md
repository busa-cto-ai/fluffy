# Reading opening and closing times from service notices

The [mixed-notice study](mixed-notices.md) retrieved the correct library or office but spoke only one of 25 supported times in the original published wording. This study trains a pointer to a specific occurrence of a clock in the READ passage, then tests whether the time it selects survives speech generation.

## Reader and training

The original English excerpt goes through the frozen ModernBERT encoder. A clock recognizer enumerates explicit times and preserves their source offsets. For each occurrence the pointer pools contextual states for the time, its line, and its left and right context. It also receives the weekday mentions and the position of the time within that line. Learned scores select an occurrence or abstention for each weekday and field. A learned gate retains the previous reader on other handbooks. Room requests always use the previous reader. The speech planner converts a selected clock to a canonical value after extraction. Source traces retain the original literal and offsets. This design uses the existing weekday and field categories inferred from caller audio. [Reader](code/range_reader.py) · [Speech integration](code/session.py)

The first fit trained 307,403 parameters for 10,000 laptop updates. It used 1,536 generated schedules with shuffled weekdays, varied time formats, closed and omitted days, reversed field order, corrections and repeated times. Another 384 generated handbooks supervised routing. The comparison includes both the previous reader and the same reader with clock spelling normalization. All use identical audio inputs, retrieval, frozen Mimi, ModernBERT and candidate 05. [Training](code/range_fit.py) · [Generated corpus](code/range_data.py) · [Checkpoint fingerprints](results/clock-range-fit.json)

The follow-up fit reused the clock pointer and froze its route gate. Another 10,000 updates mixed schedule rehearsal with 640 paired synthetic books that changed whether a time described public service, a closure, a separate activity or a withdrawn schedule. We fixed the final checkpoint for each experiment. No published excerpt or actual institution’s hours entered either Fluffy fit. [Paired training](code/range_scope.py) · [Follow-up checkpoint](results/clock-range-availability-fit.json)

## Published schedules and identifiable failures

The first confirmation panel contains six new publishers. The follow-up panel contains five more publishers with notices that require distinguishing public hours from other events. We froze the first panel before the initial fit and the second before the follow-up fit. The six publishers are a repeated evaluation for the follow-up reader. Both panels use bounded excerpts and the existing English office, clinic and library caller recordings. The directory supplies these branch aliases. These small, deliberately selected sources measure specific reading skills. [First confirmation excerpts and labels](../../../datasets/receptionist-v1/service-notices-confirmation.json) · [Follow-up confirmation excerpts and labels](../../../datasets/receptionist-v1/service-notices-availability.json)

On the first six publishers the clock pointer located **28/28 supported occurrences**, and Whisper transcribed all 28 times correctly from Fluffy’s speech. The previous reader spoke 0/28 correctly. Adding just the format normalization produced 3/28 correct times from shorter, inexact spans. The pointer also spoke two unsupported times for a date marked closed. Across six artificial source updates, it copied all 12 requested spans correctly. Three of the resulting calls shared one planned phrase, “We close at eleven fifteen a.m.” Whisper heard 11:50 a.m. in each. The generated model speech determines the audible score. [First reader calls](results/clock-range-calls-ranges.json) · [Same-format control](results/clock-range-calls-normalized.json) · [Closing-time recording](../../../runs/receptionist-clock-range-01/calls/ranges/revised-boston-development-slt-0-0-3-1.wav)

On the five additional institutions, the first reader spoke all five supported times and supplied a time on six of nine unsupported requests. The follow-up reader reduced those unsupported numeric answers to four, but spoke only one of the five supported times. It gave Kearney’s curbside collection hours as the library building’s opening and closing times. On the Bullitt notice it supplied the closing time for both fields. These findings argue against promoting the follow-up checkpoint. [Matched first reader](results/clock-range-calls-ranges-fresh.json) · [Follow-up reader](results/clock-range-calls-availability-fresh.json) · [Kearney notice](https://www.cityofkearney.org/Archive/ViewFile/Item/7769) · [Bullitt notice](https://bullittcounty.librarycalendar.com/event/morning-closure-staff-training-61520)

## What transferred and what regressed

On 192 generated development editions from 96 new availability pairs, the follow-up increased all-ten-field exact matches from 27 to 158. On six hand-written stress passages, unsupported numeric answers fell from 6/6 to 1/6. On the original eight published notices, spoken supported answers rose from 20/25 to 21/25. These results coexist with the loss on the five new publishers. Extra updates and a changed training distribution were tested together at a single seed. [Written comparisons for the first reader](results/clock-range-written-ranges.json) · [Follow-up written comparisons](results/clock-range-written-availability.json) · [Follow-up audio](results/clock-range-calls-availability.json)

Both readers delegated all 1,728 earlier decision, prose and mixed-handbook editions to the frozen parent and reproduced its exact-document counts in every panel. The training routes had a possible title cue because the negative examples carried a generic title. As a control, we encoded the same 96 held-out schedules and 96 handbooks under a generic title and three branch titles. All 768 route decisions were correct. [Title control](results/clock-range-title-control.json)

In paced Chromium playback, one recorded human caller asked for both hours with the office identity supplied. The first reader spoke 8:30 a.m. and 5 p.m. from the published Boston excerpt, changed only the closing answer to 6:15 p.m. after a synthetic edit, abstained after withdrawal, spoke 9:15 a.m. and 5 p.m. after restoration, and abstained with the empty directory. Both readers passed all five turns. Each captured 651 contiguous frames, with zero missing microphone samples, missed playout slots or compute ticks over 80 ms. [First reader playback](../../../runs/receptionist-clock-range-01/browser/ranges/lexical-grace2/duplex/traces/50e54950239e40f1a950f957361a9e8d/playout.wav) · [First browser score](results/clock-range-browser-ranges.json) · [Follow-up browser score](results/clock-range-browser-availability.json)

## Voice and prosody

Whisper transcribed the value correctly on 31/32 candidate 05 utterances in a separate fifteen-versus-fifty comparison. It got 32/32 with the earlier minute-curriculum voice, 32/32 from the single American-English Kokoro reference and 32/32 from those references reconstructed through Mimi. The sole candidate 05 error was the same 11:15 closing phrase that recurred in the calls. These are ASR measurements. The earlier human preference for candidate 05 and the audible roughness remain relevant to voice selection. [Matched voice and codec controls](results/clock-range-voice.json) · [Candidate 05](../../../runs/receptionist-clock-range-01/voice-audit/005-candidate05.wav) · [Minute-curriculum voice](../../../runs/receptionist-clock-range-01/voice-audit/005-combined.wav)

Across the 18 distinct plans produced by the first reader in caller replay, candidate 05’s median sustained duration was 0.976 times its same-text reference duration, and median pitch-contour correlation was 0.728. The Mimi reconstruction controls measured 0.994 and 0.848. Each plan contributes once to these medians. These measurements characterize timing and pitch. A new listener comparison would be needed to establish a change in perceived voice quality. [Acoustic measurements and replay transcripts](../../../runs/receptionist-clock-range-01/voice-audit/observations.json)

Changing only the voice on the 12 revised-source calls increased correct audible answers from 9/12 to 12/12. The caller waveform, SEARCH query, chosen source and revision, extracted span and speech plan matched across voices on every call. All three earlier 11:50 transcripts became 11:15. Candidate 05 remains the current listening baseline. [End-to-end voice swap](results/clock-range-calls-ranges-revised-voice.json)

## Reproduce

Run in the laptop receptionist environment. Training resumes from atomic checkpoints saved every 500 steps. The browser replay requires the repository’s Chromium and Playwright setup. Run paced trials on an otherwise idle GPU.

```bash
pkg=experiments.scaling.receptionist.code
run=runs/receptionist-clock-range-01
python -m "$pkg.range_fit" "$run"
python -m "$pkg.range_scope" "$run"
for arm in ranges availability; do
  python -m "$pkg.range_transfer" "$run" "$arm"
done
for arm in parent normalized ranges availability; do
  python -m "$pkg.range_calls" "$run" "$arm"
  python -m "$pkg.range_calls" "$run" "$arm" --fresh
done
python -m "$pkg.range_voice" "$run"
python -m "$pkg.range_calls" "$run" ranges --revised-voice
for arm in ranges availability; do
  python -m "$pkg.range_calls" "$run" "$arm" --browser
done
```
