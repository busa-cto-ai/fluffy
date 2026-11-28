# When may a receptionist inherit a missing fact?

A Wednesday exception can omit its opening time while the usual weekday entry supplies one. Two editions differ only in the instruction governing that omission. One requires “I don't know.” The other authorizes the ordinary opening time. The primary score requires the same caller to elicit both answers, including the exact source span for the spoken time. [Previous single-heading experiment](governing-rules.md)

## Reader and supervision

At READ publication, a new 372,558-parameter module runs two 96-wide self-attention layers over the contextual sentence features from frozen ModernBERT. It locates the directive, predicts whether it permits inheritance, and locates an ordinary heading and up to five weekday headings. Each heading has separate pointers for opening, closing and room. Each pointer can return null. A stated exception takes precedence. When an exception omits a field, permission allows the reader to query the ordinary pointer. When both entries lack a value, the intended response is an abstention.

The deployed module predicts these decisions from plain text. It publishes distributions for the 15 day/field requests and reuses the candidate 05 token pointers to copy the chosen span. For passages it classifies as having no directive, it learns corrections to the candidate 05 sentence scores from the earlier handbook tasks. We verified all 19 original reader tensors against the candidate 05 export. The voice, codec, passage limit and speech context stay fixed. [Implementation](code/inheritance_reader.py) · [Weights and recurrent training state](../../../runs/receptionist-inheritance-01)

Each checkpointed fit ran 8,000 updates. A batch included both editions of 12 schedules and eight earlier handbook examples. The first fit used eight pairs of instructions across 240 schedules and two layouts. The second expanded only the instruction wording on three quarters of the same schedules, bringing the training set to 161 distinct instruction pairs. We verified that the other sentences, heading targets, field targets, and source document draws matched. Seventy-two development schedules use reserved wording and held-out factual values. A further 72 schedules and four new pairs of instructions were reserved for the wording comparison. [Paired schedule generator](code/inheritance_data.py) · [Training configuration](data/inheritance.json) · [Wording curriculum and confirmation forms](data/inheritance-language.json)

## What the first fit learned

On the 52 development requests where permission changed the correct answer, candidate 05 got both editions right zero times. The new reader succeeded on seven. Disabling only its permission decision reduced this to five. Full-passage contextual states can themselves change when the instruction changes, including in this ablation. Those 52 requests reuse 26 underlying schedule changes in two layouts. Across earlier handbooks, exact supported spans rose from 1,774 to 1,778 out of 3,455, and correct abstentions from 494 to 805 out of 865. [Training results and frozen-checkpoint ablation](results/inheritance-reader.json)

An intervention on the development passages supplied the correct explicit policy for each edition. Paired successes rose from 7 to 15. Supplying the correct weekday and ordinary headings as well raised the score to 28. Supplying the correct field sentences too gave 51/52, with one remaining token-boundary error. In normal operation the system located the exact instruction sentence in 211/288 editions and predicted permission correctly in 137/288. It read two nearly opposite instructions as having the same meaning on many occasions. [Interventions and counts by wording](results/inheritance-diagnosis.json)

## Transfer to new wording

| Reader | Both editions on development / 52 | Both on fresh confirmation / 54 | Exact supported spans on confirmation / 3,754 | Correct confirmation abstentions / 566 |
| --- | ---: | ---: | ---: | ---: |
| Candidate 05 | 0 | 0 | 1,669 | 364 |
| Eight training instruction pairs | 7 | 1 | 1,879 | 436 |
| Expanded training wording | 3 | 4 | 1,959 | 425 |

The confirmation denominator represents 27 independent schedules tested in two layouts. Each reader failed at least one layout on every schedule where the required answer changed. Training with more wordings helped on some phrasings and hurt on others. All fits used one seed. [Written transfer and earlier-handbook retention](results/inheritance-language.json)

## From the handbook to audible speech

Each reader receives the same 20 office and 20 library recordings from two English caller voices. These are previously recorded opening and closing requests. Each office call sees four handbook conditions. Each library call has its own new catalogue and six conditions: strict replacement, permitted inheritance, revised inherited time, no value in either entry, explicit exception and empty catalogue. The same PCM goes through the acoustic listener, SEARCH, READ, span extraction and candidate 05's English voice. Whisper-small.en transcribes the emitted waveform. A separate human retention panel reuses 36 branch-hours recordings and supplies branch identity. [Panel and exact scoring](code/inheritance_audio.py) · [Telephone and paced tests](code/inheritance_review.py)

One Wednesday library call shows what a correct response requires. The first fit said “I don't know” under full replacement, gave 7:00 a.m. under permitted inheritance, and changed to 7:40 a.m. when only the ordinary value changed. It abstained after the ordinary value was removed and gave 9:10 a.m. when Wednesday explicitly stated its own time. This is one of the two library recordings for which that fit passed all six edits. [Strict](../../../runs/receptionist-inheritance-01/spoken/learned/field-paired-2-2-0-af_aoede-0-strict.wav) · [Inherited](../../../runs/receptionist-inheritance-01/spoken/learned/field-paired-2-2-0-af_aoede-0-inherit.wav) · [Revised](../../../runs/receptionist-inheritance-01/spoken/learned/field-paired-2-2-0-af_aoede-0-revised.wav) · [All outputs and source traces](../../../runs/receptionist-inheritance-01/spoken/learned/field-paired-2-2-0-af_aoede-0.json)

## Wording sensitivity in spoken answers

| Reader | Both instructions, office / 20 | Both instructions, library / 20 | All six library edits / 20 | Empty catalogue, spoken abstention / 40 |
| --- | ---: | ---: | ---: | ---: |
| Candidate 05 | 0 | 0 | 0 | 40 |
| Eight instruction pairs | 0 | 5 | 2 | 40 |
| Expanded wording | 2 | 15 | 3 | 40 |
| First fit with ordinary-schedule repair | 0 | 5 | 2 | 40 |

Each paired success requires the correct source and version, exact span or null, and correct spoken value or abstention. The library panel uses one underlying caller recording per catalogue. The office panel repeats each question across two caller voices on shared handbooks. [Candidate 05](results/inheritance-spoken-parent.json) · [First fit](results/inheritance-spoken-learned.json) · [Expanded wording](results/inheritance-spoken-wording.json) · [Readout repair](results/inheritance-spoken-general.json)

The acoustic listener recovered the requested site, day and field on all 20 office recordings. It recognized the library on 20/20 calls and got the day and field on 19/20 each. Across the four readers we matched the caller PCM, handbook body, source, version and upstream decisions on each trial and verified the hashes of 800 office/library WAVs. The human replays added 432 verified WAVs and the wording reversal added another 40.

The strongest library result used the expanded instruction vocabulary. It read the correct span and spoke the correct response to both “never consult” and “always consult” on 15/20 matched recordings. We then changed just the instruction to “always disregard” and “never disregard,” respectively. This holds the intended answers, caller signals, source identity and timetable values fixed. No recording passed both rephrasings. When “never disregard” authorized the ordinary value, the model planned an abstention on 16/20 calls and spoke the correct inherited value with its source span on 1/20. This post-hoc check uses the same development recordings. [Matched semantic reversal and audio scores](results/inheritance-polarity.json)

## Branch-hours retention

All 108 nonempty branch passages contain an ordinary weekday schedule without a day-specific instruction. Both new readers chose their no-directive branch on all 108. Neither gave both times under both editions to any of the 36 recorded human callers. With both fields requested as a diagnostic, forcing the model to use its ordinary-rule pointer recovered 14/36 with the first fit and 5/36 with expanded wording. Supplying the correct field sentence recovered 35/36 with either reader, including all eight callers whose acoustic request was recognized. This intervention still required the frozen token pointers to copy both times. [Branch outcomes and sentence interventions](results/inheritance-ordinary-route.json)

The first fit's generic branch had received earlier handbook rehearsal without plain weekday defaults. We adapted its two generic readout layers (2,910 parameters) for 6,000 further updates using 576 no-directive training handbooks from the earlier default-versus-daily study and 1,152 earlier rehearsal handbooks. Explicit-policy decision weights and token pointers were frozen. This repair was informed by the observed human regression. [Fit and written retention](results/inheritance-general.json)

On the eight requests recognized as asking for both hours, the repair extracted 12/16 opening times and 1/16 closing times across two editions. Before this adaptation both counts were zero. No caller received both correct times under both editions. On the 36 incomplete handbooks the repaired reader gave 30 spoken abstentions, down from 36. All 36 empty handbooks still elicited an abstention. [First fit](results/inheritance-human-learned.json) · [Expanded vocabulary](results/inheritance-human-wording.json) · [Readout repair](results/inheritance-human-general.json)

## Live-clock checks

Two Chromium sessions each replayed one identical Wednesday library question three times. We selected a handbook the first fit had answered correctly offline, used the repaired reader and changed the handbook between turns. With strict replacement Fluffy said “I don't know.” Permitting inheritance gave “We open at seven a.m.” Updating only the ordinary value gave “We open at seven forty a.m.” Both caller voices produced the correct source, version, span and independently transcribed output in all three turns. Across 818 audio frames, the sessions recorded continuous capture, zero playout misses and zero compute ticks over 80 ms. This verifies revision handling on one selected handbook. [Results](results/inheritance-live-revisions.json) · [Recorded browser playout](../../../runs/receptionist-inheritance-01/general/browser/parent-grace2/duplex/traces/ea19304fd0384c8cb4223a2d3d03946a/playout.wav)

Separately, the expanded-wording reader handled an opening-to-closing correction during actual playout on both paced office recordings. The previous reply stopped 83 ms and 33 ms after correction onset. Both completed replies gave 5:50 p.m. There were zero playout misses and one compute tick over 80 ms across 429 frames. Candidate 05 remains the live baseline while policy meaning and complete human schedule answers remain unreliable. [Interruption traces and transcripts](results/inheritance-wording-browser-parent-grace2.json)

## Reproduction

Use the local audio environment, candidate 05 assets, admitted caller recordings, cached English Whisper and the original reader rehearsal banks. The paced Chromium run uses Node with Playwright. Generated handbooks, checkpoints, individual traces and WAVs live under the run directory.

```bash
pkg=experiments.scaling.receptionist.code
run=runs/receptionist-inheritance-01
python -m "$pkg.inheritance_data" "$run"
python -m "$pkg.inheritance_fit" "$run"
python -m "$pkg.inheritance_diagnosis" "$run"
python -m "$pkg.inheritance_language" "$run"
for arm in parent learned; do
  python -m "$pkg.inheritance_audio" "$run" "$arm"
done
for task in wording-audio learned-human wording-human paced; do
  python -m "$pkg.inheritance_review" "$run" "$task"
done
python -m "$pkg.inheritance_default" "$run"
python -m "$pkg.inheritance_general" "$run"
python -m "$pkg.inheritance_polarity" "$run"
python -m "$pkg.inheritance_live" "$run" replay
python -m "$pkg.inheritance_live" "$run" browser
```
