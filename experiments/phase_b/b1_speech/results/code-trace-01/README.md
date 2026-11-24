# Where B1 first chooses the wrong color

The frozen 550-step phrasing checkpoint generated “blue” on 31 of 32 additional training recordings. We traced the first reference code that distinguished the two answers in each of the 16 pairs, then replayed a failed pair and the sole successful pair through the streaming policy. [Parent experiment](../phrasing-fit-01/README.md)

## First decision

All pairs first differed on the first supervised voice tick, at codebook 0. For these particular SLT recordings the red onset token was 632 and the blue onset token was 341. With the prepared user codes and the reference assistant history, blue ranked first and red second among 2,048 codes on **all 32 examples**, in both FP32 and training-style BF16. In FP32 the blue-minus-red logit was higher for the blue input than for its matched red input in 15/16 pairs. The input shifted the scores without changing the winning token. [Ranks, logits and input-code differences](report.json)

## Change one code and listen

The failed pair used kal saying “Today I choose red/blue. Which color did I choose?” On tick 44 both runs began speaking on schedule, with identical quiet assistant history through that decision. On GPU the blue-minus-red logit was +2.03 for the red input and +2.21 for blue. Local Whisper small.en scored these decoded replies.

| Replay | Red input | Blue input |
| --- | --- | --- |
| Free-running, prepared input codes | Blue | Blue |
| Free-running, streaming input codes | Blue | Blue |
| Reference previous assistant frame at every tick | “then” | Blue |
| Force only onset code 632, then generate freely | Red | Red |
| Force only onset code 341, then generate freely | Blue | Blue |

The clamp supplies just one of eight codes on one tick. Later codebooks on that tick, subsequent frames and voice timing are model predictions. Separate CPU preparation and GPU re-encoding differed on 5/512 user codes for the red input and 8/512 for blue. Both input paths produced the same word. On the separately selected successful rms red case, the live model started one tick early. It said red with streaming user codes and blue with prepared user codes. Changing the code at the scheduled onset was already too late to change that spoken word in this case. All four unmodified streaming replays reproduced the prior listening WAV hashes.

## Can a separate classifier read the color?

A linear ridge classifier took one vector from the frozen speech branch on each recording. Separate probes used the last tick allotted to the statement in the pair or the scheduled answer onset. The manifest supplied the timing, and assistant feedback stayed silent up to each measurement. Inputs were GPU-encoded. Each classifier centered features using its training rows and used a fixed penalty of 0.01 times the mean squared centered feature norm. No reserved rows entered the fit. Each prediction used a single recording.

| Both colors correct | Fit on all four training forms and score those recordings | Leave one training form out at a time | Two reserved forms |
| --- | ---: | ---: | ---: |
| End of statement | 16/16 | 16/16 | 2/8 |
| Scheduled answer onset | 16/16 | 7/16 | 3/8 |

At response onset the probe recovered 11/16 individual reserved words and both colors on 2/4 familiar-voice and 1/4 held-out-voice pairs. The frozen speech state carries some usable color information. Its own audio head still chose blue on every prepared training input at the scheduled onset. The probes use known timing, make no sound, and reuse an already inspected reserved panel. Their scores estimate neither autonomous speech accuracy nor broad English comprehension. [Probe predictions](readout.json)

The next training comparison can keep the speech core frozen and update only the first codebook head. Start both arms from this checkpoint and give them the same recordings and optimizer budget. Compare ordinary voiced-code supervision against extra weight on the first codebook at voice onset. Let the full policy determine when to speak and feed back its own predictions. Score actual audio, early speech and quiet controls, with fresh phrasing reserved for confirmation.

## Reproduction

Use the local checkpoint, regenerated source data and pinned model caches from the parent experiment. WAVs and intermediate outputs go to a fresh run directory.

```bash
python -m experiments.phase_b.b1_speech.code.trace_pair --out runs/b1-code-trace-replay
python -m experiments.phase_b.b1_speech.code.color_readout --out runs/b1-code-trace-replay/readout.json
```
