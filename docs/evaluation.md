# Evaluation

The B4 behavioral baseline can be replayed from a verified model directory. Its small English microphone inputs are in Git. The receptionist study defines a separate held-out evaluation for unfamiliar callers, revised schedules and unseen answers. [Reproduce the baseline](../models/README.md#use-the-same-release-for-evaluation-and-serving) · [Receptionist cases](../experiments/scaling/receptionist/README.md#data-and-evaluation)

For receptionist telephone replay, score request detection, selected handbook and revision, exact spans, and the transcribed output. Record whether the two-field lookup fired once after the complete request, and whether the deployment supplied the branch. [Spoken four-edition trials and timing controls](../experiments/scaling/receptionist/telephone-listener.md)

For a learned lookup gate, report the fraction of unrelated turns that trigger SEARCH alongside the fraction of genuine requests it suppresses. Measure audible abstention separately from silence. When many calls produce the same disputed clock phrase, retain the full-utterance transcription and compare the identical closing samples in isolation. [Recorded caller and voice controls](../experiments/scaling/receptionist/recorded-fields.md)

## Checks before training

Run these modules from the repository root with the dependencies and pretrained assets in the [setup guide](../src/README.md).

| Command | What it checks |
| --- | --- |
| `python -m evals.check --pilot` | Causal audio and bidirectional text calculations, SEARCH addresses, evidence visibility, gradients and the full pilot dimensions |
| `python -m evals.audio` | Frozen Mimi encoding and decoding, final partial frame and scripted mute during WAV replay |
| `python -m evals.scaling` | Staged loss and gradient calculations on small fixtures |
| `python -m evals.stage_io` | Stage data loading, checkpoint resume and transfer on short fixture runs |

## Behavioral gates

**Receptionist handbook revisions.** Repeat the same recorded question while replacing the handbook. Score each turn against its source version, exact supporting span or abstention, and the words transcribed from browser playout. Report how many recordings pass every edition. Alternating answerable and retired facts exposes readers that always copy or always abstain. [Matched editions and recorded results](../experiments/scaling/receptionist/instruction-scope.md) · [Per-field withdrawals, competing values and held-out wording](../experiments/scaling/receptionist/field-binding.md)

**Speech and interruptions.** Replay from user audio with the policy feeding back its own emitted codes. Score answer correctness, intelligibility, premature speech and silence controls. For a live B2 trial, interrupt an audible answer with a correction. Record capture continuity, time to stop, the corrected spoken answer and missed frame deadlines. [B2 human microphone result](../experiments/phase_b/b2_duplex/results/operator-01/report.json) · [B1 scoring](../experiments/phase_b/b1_speech/README.md) · [Phase criteria](../plan.md)

**Evidence.** Replay each of three identical questions with original, swapped and withheld evidence. Blind listeners transcribe the fact they hear. Score the spoken answer separately from the time between backend completion and first-visible tick. The published nine-trial CPU run tested wiring with random speech weights. The trained B3 feasibility run scores external English Whisper transcripts of generated speech, browser-rendered epochs, publication latency, and no-tool controls. Its answer inventory contains eight facts plus explicit abstention. [Experiment and scorecards](../experiments/phase_b/b3_evidence/README.md) · [Panel instructions](../src/README.md#compare-what-the-two-voices-say) · [Measured wiring results](../evals/evidence-01/panel-smoke.json)

**Tool use.** B4 starts with an empty bank and scores the actual SEARCH string, source and version bound to the READ address, publication order and fact transcribed from generated speech. Matched trials vary rank, description and body independently. Controls cover archive-only and empty results, a direct no-lookup turn, a same-referent follow-up and a READ held across a correction. Paced Chromium trials additionally score microphone continuity, missed playout slots and time to the last audible sample of the interrupted answer. [B4 scorecards](../experiments/phase_b/b4_retrieval/README.md) · [Tool protocol](tool-protocol.md)
