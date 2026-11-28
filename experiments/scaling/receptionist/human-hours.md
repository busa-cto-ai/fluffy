# Can a caller ask for both branch hours?

A caller who asks “What are the local branch hours?” usually needs both ends of the schedule. The original listener could choose one of opening time, closing time or room. The experimental listener adds a fourth choice. Each requested boundary comes from the same authorized handbook revision. [Study design](data/human-hours.json)

## Speech, retrieval and output

A 12,609-parameter head attends to the frozen causal speech states at the normal endpoint. A positive gate selects both fields. Otherwise the original three field logits determine the request. The 6,000-update fit used 160 synthetic English questions in two training voices, each in wideband and simulated telephone bandwidth, plus single-field rehearsal. All 320 new training tracks had one endpoint. The checkpoint preserves every parameter of the original listener. [Training results](results/human-hours-training.json) · [Listener implementation](code/callers.py)

For a combined request the runtime performs one SEARCH and, if the pointer finds a candidate, one version-bound READ. It encodes the passage once. Two field queries use that same published bank and weekday to select an opening span and a closing span. Both returned strings must be renderable as times. The existing candidate 05 voice generates one clause per boundary and its frozen Mimi decoder plays both in sequence. A missing or malformed span yields “I don't know.” A reader that mistakenly selects a plausible time remains capable of saying a wrong answer. [Grounding and speech path](code/session.py)

## Paired evaluation

One English caller per speaker requested local branch hours in 36 HarperValleyBank recordings. The panel covers 18 distinct word sequences after removing a noise annotation. Seventeen callers said exactly “what are the local branch hours.” Each caller asked for a schedule with no specific day or modeled service. The experimental branch handbook therefore gives the same schedule for every modeled weekday. One control supplies the branch's office identity at runtime. A second lets the listener choose the service normally. Each directory contains the current and archived office schedule, or is empty. The archive never supplies the gold answer. [Audio, attribution and preparation](../../../datasets/receptionist-v1/README.md#human-requests-for-branch-hours)

The evaluation replayed each caller's recorded question through four policies under four handbook conditions. The arms are the parent listener, the learned gate with branch scope, the learned gate with its own service selection, and a scoped policy that always requests both hours. The original and revised handbooks assign distinct opening and closing times, the partial handbook supplies only opening time, and the empty directory supplies neither. Whisper scores the generated PCM including meridiem and order. The input transcripts are evaluation measurements and never enter retrieval. Offline replay waits for the actual worker and measures completed answers. It does not measure live latency.

## Recognition and handbook layout

Every original human clip, matched synthetic reading and synthetic single-field control produced one turn. The experimental gate selected both hours for 8/36 human callers and 30/36 matched readings. All eight human successes also succeeded in the synthetic voice. On 100 held-out opening/closing requests, the gate triggered zero times and the original field classifier remained correct on 91. An always-both rule would miss all 100. Whisper recognized both “branch” and “hours” in 30/36 human clips. Together these observations locate a transfer problem between the matched synthetic and telephone recordings. Speaker, delivery and channel change together. Human single-field false positives remain unmeasured.

Across the 576 primary replays with a single default rule, no arm spoke both correct times on an answerable recording. With branch scope supplied, each arm opened the correct revision on 36/36 calls in each nonempty condition. Without it, the learned listener and retriever opened the intended revision on only 6/36 per condition. All four arms audibly abstained on all 36 empty directories. A correct empty-directory response alone therefore overstates the reader's usefulness. [Primary spoken scorecard](results/human-hours-spoken.json)

A follow-up supplied both the office and the combined request, then queried every weekday. With the times written once as the default weekday arrangement, the correct current document was opened on all ten answerable edition/day pairs. The reader abstained on all ten. Writing the *same times* in five explicit weekday entries yielded the exact opening and closing spans and both complete spoken sentences on 10/10. With closing time removed or the directory empty, the combined policy abstained on all ten controls under each layout. This isolates a reader sensitivity to how an equivalent schedule is written. It also verifies that two fields can reach the same generated speech stream. [Reader and audio controls](results/human-hours-layout.json)

Replaying the same 36 human recordings against the explicit weekday rows, with the branch identity supplied, gave both exact spans and both audible times under both revisions on **8/36** requests. The other 28 each selected a single field. With the closing row value deleted, only 20/36 said “I don't know.” The five-row layout changes both weekday cues and repetition, so their individual contributions remain open. These are exploratory development results. The head has not met the standard for the live receptionist. [108 matched spoken replays](results/human-hours-transfer.json)

One recorded caller asked “what are the local branch hours.” With identical input PCM, the generated reply changed from 7:40 a.m. and 4:30 p.m. to 10 a.m. and 12:50 p.m. Deleting closing time elicited an abstention. [Caller](../../../work/receptionist/human-fields/clips/1258ddf80f084499.wav) · [Original reply](../../../runs/receptionist-human-hours-01/spoken-explicit/1258ddf80f084499-original.wav) · [Revised reply](../../../runs/receptionist-human-hours-01/spoken-explicit/1258ddf80f084499-revised.wav) · [Closing time omitted](../../../runs/receptionist-human-hours-01/spoken-explicit/1258ddf80f084499-partial.wav)

## Reproduction

Start with the local single-voice study environment, candidate 05 weights, Kokoro teacher, Whisper-small.en and the training-only rehearsal states from the weekday-speaker experiment. Run the following commands from the repository root. Training and spoken replay use the laptop GPU. The optimizer checkpoints every 500 updates. Completed four-condition replays are saved per caller.

```bash
python3 datasets/review/harper_hours.py
pkg=experiments.scaling.receptionist.code
run=runs/receptionist-human-hours-01
python -m "$pkg.hours_data" train
python -m "$pkg.hours_data" twins
python -m "$pkg.hours_fit" "$run"
python -m "$pkg.hours_review" "$run"
python -m "$pkg.hours_layout" "$run" --device cpu
python -m "$pkg.hours_transfer" "$run"
```
