# Listening during a spoken correction

The port 9004 model stopped speaking when interrupted but missed the second Onyx request. Replaying that waveform through the baseline session isolated the failure. At the final decision tick the name head assigned Bravo 99.86%, the constrained query readout assigned Bravo 99.98%, and the request gate assigned “request” 26.86%. These are model scores on one recording. The low request score suppressed the lookup. [Decision trace](results/baseline-trace/report.json)

## Experiments

All three fits start from the same owned neural speech checkpoint. The acoustic output head, vocoder, causal Transformer, shipment-name classifier and query decoder retain their original weights. The asynchronous runtime and evidence path run for both comparison arms.

| Fit | What learns | When the session uses it |
| --- | --- | --- |
| Linear gate | 98 weights and biases on the original 48-value maximum | Long standalone or interrupted utterances |
| Context gate | A two-layer request classifier using the maximum and the running mean of frozen acoustic observations | Same long-utterance decisions as the linear gate |
| Interruption gate | A separate causal convolutional detector and classifier using peak and mean acoustic features | An utterance that begins during assistant output and exceeds 16 ticks (640 ms). The original listener handles other turns. |

The interruption flag is per session. It is set by a user onset during assistant output, carried through short pauses within that utterance, and cleared at the next utterance boundary. Only the live state supplies the flag. The training objective distinguishes requests and corrections from incidental mentions and unrelated speech. Each checkpoint is saved in its own run directory. [Linear fit](results/gate-01/training.json) · [Context fit](results/context-01/training.json) · [Interruption fit](results/repair-01/training.json)

## Data and scoring

The first two fits use 1,281 prior training sequences and 270 additional augmented sequences. The new phrases were rendered with Echo, Nova and three local Flite voices. Shimmer and Onyx supplied 24 evaluation recordings with distinct wording. The third fit adds 36 synthetic training recordings rendered with Echo and Alloy. Twenty new Fable and Shimmer recordings with separate templates form its confirmation set. All inputs are synthetic. [Initial split](data/split.json) · [Additional training and confirmation split](data/dialogue.json)

In interruption trials, the assistant must first produce measurable audio for the opposite shipment. We then send the test utterance while capture and synthesis continue. A correction passes only if output is cut on the first incoming frame, exactly one lookup retrieves the new source, and the complete expected speech-unit sequence follows. An incidental mention must cut the old reply and produce zero calls and zero new speech units. The socket replay and independent transcription separately test transport and the generated waveform.

## Results and decision

| Correct trials | Port 9004 | Linear | Context | Interruption |
| --- | ---: | ---: | ---: | ---: |
| Fresh requests, standalone | 7/8 | 7/8 | 8/8 | 7/8 |
| Fresh corrections during speech | 5/8 | 4/8 | 4/8 | 7/8 |
| Fresh mentions ignored during speech | 6/8 | 6/8 | 6/8 | 6/8 |
| Previously unfamiliar requests, standalone | 4/8 | 5/8 | 3/8 | 4/8 |
| Confirmation corrections during speech | 6/8 | — | — | 6/8 |
| Confirmation mentions ignored during speech | 5/8 | — | — | 1/8 |

Each group of eight comprises two templates, two names and two voices. The initial panel informed the third experiment. The confirmation wording and recordings were reserved for its comparison with the baseline. The interruption detector also received additional training recordings, so its result measures the combined change in data and architecture. [Linear comparison](results/panel-gate/report.json) · [Context comparison](results/panel-context/report.json) · [Interruption and confirmation comparison](results/panel-repair/report.json)

All three preselected socket trials cut the first reply on the first voiced correction frame. The original Onyx exchange again missed Bravo, returning all 285 frames. Port 9004 also missed the preselected Shimmer correction in a direct socket replay. Port 9005 recovered it. The Shimmer and Fable candidate exchanges returned 222/222 and 256/256 frames. Blind ASR recovered 14:15 in both. Fable’s prefix transcribed as “It was at.” The measured 44–46 ms from correction onset to receipt of the faded frame excludes speaker playback. [Onyx trace](results/onyx-replay/report.json) · [Shimmer baseline trace](results/shimmer-baseline/report.json) · [Shimmer transcript](results/shimmer-replay/transcripts.json) · [Fable transcript](results/confirmation-socket/transcripts.json)

In isolated CPU replay, all six paced scenarios passed and maximum submission lateness was 7.01 ms on the 40 ms clock. During a concurrent run, stale and withheld trials exceeded the submission deadline with maxima of 48.05 and 51.73 ms. Their grounding checks passed. [Isolated timing](results/duplex-isolated/report.json) · [Concurrent timing](results/duplex-repair/report.json)

**Keep port 9004 as the default.** The candidate triggered seven lookups on eight confirmation mentions. These include a pet name and a word in a song. The next training comparison should pair a correction and a mention with the same shipment, overlapping words and similar timing. Hold out entire wording families and report correct lookup and false lookup separately. Human performance on these checkpoints remains unmeasured.

## Reproduction

Use the owned pilot's PyTorch environment and run from the repository root. The included recordings support offline training and replay. New runs require fresh output directories.

```bash
exp=experiments/phase_b/correction_listener
mod=experiments.phase_b.correction_listener.code
python -m "$mod.diagnose" --out "$exp/results/my-trace"
python -m "$mod.train" --out "$exp/results/my-linear"
python -m "$mod.train" --context --out "$exp/results/my-context"
python -m "$mod.repair" --out "$exp/results/my-repair"
ckpt="$exp/results/my-repair/policy.pt"
python -m "$mod.evaluate" "$ckpt" --confirm --out "$exp/results/my-eval"
python -m experiments.phase_b.owned_duplex.code.replay --checkpoint "$ckpt" --out "$exp/results/my-duplex"
```
