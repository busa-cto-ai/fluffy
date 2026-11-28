# Acoustic loss weights and spoken facts

Three 320,960-parameter recurrent decoders start from identical weights. Each predicts the seven residual Mimi symbols from the same frozen speech frames and its own earlier choices. All three see the same utterances, aligned transitions, paired pitch targets and 12,000 optimizer updates. The codec, phone durations, codebook 0, text context and retrieval are fixed. The starting renderer is the paired-voice checkpoint. Candidate 05 supplies the separate active-system comparison. [Registered protocol](data/voice-loss-balance.json)

| Training arm | Code cross-entropy coefficient | Decoded spectral coefficient |
| --- | ---: | ---: |
| Standard | 1 | 1.5 |
| Less classification | 0.08 | 1.5 |
| More waveform | 1 | 12 |

The spectral term compares four STFT resolutions on the hard-decoded waveform every eighth update. Acoustic embedding error, change between neighboring embeddings and the paired pitch term have the same coefficients in all arms. Total training losses use different scales. [Trainer](code/depth_fit.py) · [Checkpoint convergence scorer](code/depth_curve.py)

## Checkpoint selection

At update 12,000 the standard fit, lighter classification loss and heavier waveform loss matched 11, 10 and 9 of 16 calibration pitch directions respectively. Whisper recovered 38, 39 and 40 of 48 complete calibration sentences, including 47, 47 and 48 exact numeric sequences. All three cleared the calibration requirements. The registered rule selected the lighter classification loss from the two challengers before running development assessments.

## What changed in the generated voice?

The table uses generated durations. Whisper scores the decoded audio for whole sentences and factual values. Exact values include the room digits or clock time and meridiem. The pitch column counts question/statement pairs whose terminal pitch difference points in the reference direction. All fits reproduced the starting renderer's output lengths and first-codebook IDs on 216 utterances.

| Voice | Exact familiar sentences /51 | Pitch directions /12 | Exact new sentences /36 | Exact new values /36 |
| --- | ---: | ---: | ---: | ---: |
| Candidate 05, active voice | 49 | 4 | 3 | 25 |
| Starting renderer | 48 | 6 | 25 | 35 |
| Standard | 48 | 7 | 29 | 35 |
| Less classification, selected | 45 | 5 | 27 | 36 |
| More waveform | 49 | 8 | 24 | 35 |

On “I can check the room number,” the selected fit reduced aligned spectral error from 3.57 to 3.41 dB relative to its starting renderer. Across 36 previously unused factual sentences, median error moved from 3.7470 to 3.7457 dB. The improvement on the sentence that prompted the texture investigation was much larger than the change across sentences. The listener's earlier preference for candidate 05 covers the earlier blind pair. The new fits have acoustic and transcription scores only. [Earlier listening verdict](results/voice-review-05.json)

The selected fit missed six of the 51 familiar factual sentences under exact Whisper scoring. Five transcripts contained “ROM” for “room” with the correct number. The sixth transcript showed “3 at 6” for 386. On the 36 new sentences, even the codec reconstruction of the reference voice yielded only 28 exact transcripts. We therefore report the spoken value and whole sentence separately.

With reference durations, heavier waveform supervision reduced missed voicing at the transition into voiced speech from 251 to 208 of 1,975 windows across 340 onsets. The windows overlap. This measure describes periodicity and does not establish a listener preference. The previous standard-loss fit matched 3/12 pitch directions and the concurrent repeat matched 7/12. A difference of one or two pitch pairs warrants replication. [Scorecard, frozen-path checks and waveform diagnostics](results/voice-loss-balance-development.json)

## What reached the caller?

In 630 matched replays, retrieval and the planned answer agreed on every call across voices. For 90 recordings replayed against both handbook revisions, the selected fit and candidate 05 gave exact full transcripts on 69 and 78 pairs respectively. The time or room number survived both revisions on 83 and 84 pairs. Both voices abstained on all 90 empty-handbook calls. On 24 separate recorded deletion triplets the new voice reduced fully correct spoken triplets from 15 to 14 with the original fact-ranking reader and from 12 to 11 with the response-support reader. [Integrated replay and paired numeric scores](results/voice-loss-balance-development.json)

Candidate 05 stays active. The selected checkpoint missed the 49/51 familiar-sentence and 6/12 pitch requirements for another blind listen. The heavier waveform arm performed well on the familiar panel and lost five new-sentence transcripts relative to the standard arm. For a follow-up, expand the same speaker's training coverage of times and room digits in varied surrounding phrases. Reserve new sentence forms and record a blind texture judgment alongside verbatim transcription before changing the development voice.

## Reproduction

Generate the additional 36 English reference recordings in the teacher environment. Use the local speech training environment from the repository root for the GPU commands. The joint reader/voice replay uses the completed response-support reader study. [Reader reproduction](sentence-selection.md)

```bash
python -m experiments.scaling.receptionist.code.carrier_data --loss-transfer
run=runs/receptionist-loss-balance-01
python -m experiments.scaling.receptionist.code.depth_fit "$run" --loss-balance
python -m experiments.scaling.receptionist.code.loss_review "$run"
```

The trainer saves joint optimizer state every 500 updates and deployable weights every 3,000. Selection uses the fixed final weights on 48 calibration replies and 16 qualifying question/statement pairs. The selected challenger then answers 90 recorded calls across seven corpus conditions. A second replay crosses the voice with two readers on 24 recordings, each presented under three fact-deletion conditions. Whole-sentence counts use Whisper on generated audio. Paired codec reconstructions expose transcription errors in the reference controls. [Evaluation](code/loss_review.py) · [Voiced-onset diagnostic](code/voiced_transitions.py)
