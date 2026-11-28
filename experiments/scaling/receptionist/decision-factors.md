# Can the receptionist distinguish refusing a withdrawal from approving one?

The same printed opening time can remain valid after a withdrawal is refused, become invalid after withdrawal is approved, or become valid again after restoration. The [previous reader](authority-attention.md) struggled with these crossings. We trained the outcome on the same 384 English handbooks with and without labels for the two underlying decisions. The handbook supplied on each call determines the factual answer.

## Reader and comparison

At READ publication, two learned queries independently pool the frozen ModernBERT token states within each sentence. Each pool produces one binary logit. Under factor supervision the logits mean **restore** and **approve**. Either approving restoration or refusing withdrawal leaves the fact current. The module sums the probabilities of these two combinations and assigns the remaining probability to withdrawal. A separate learned gate decides which sentences state a proposed change. Other sentences follow the parent reader. Speech, field and value selection, context limits and source retrieval retain the preceding implementation. [Tensor path](code/decision_reader.py)

Both arms receive the same 3,843 new parameters, decision gate supervision and final current/withdrawn labels. Only the factor arm receives the two extra binary labels. The status-only arm has no prescribed interpretation for either latent bit. Both start from the same trained parent and run 10,000 checkpointed AdamW updates for each of two seeds. Each matched pair draws identical books and has identical fitted gate weights. All four classifiers learned the correct final status on all 1,536 changing training sentences. [Training and cached-text checks](code/decision_factors_fit.py)

## Written transfer

Each score below counts editions with all three fields and exact character offsets correct. The first panel uses six unseen decision-wording families. The second crosses four familiar action pairs with four familiar outcome pairs in two word orders, once per target field. Only one of its three sentences discusses a proposed change. The prose panel independently varies ordinary handbook wording. [Panel design](data/decision-recombination.json) · [Scores, seed comparisons and retention](results/decision-factors-written.json)

| Reader | Unseen decisions /384 | Recombined words /384 | Prose /192 |
|---|---:|---:|---:|
| Parent | 46 | 199 | 59 |
| Status only, seed 37 | 111 | 51 | 56 |
| Factors, seed 37 | 169 | 133 | 61 |
| Status only, seed 83 | 103 | 96 | 55 |
| Factors, seed 83 | 105 | 266 | 57 |

On recombined wording, the factor readers classified the changing sentence correctly on 384/384 and 383/384 editions. Both returned the correct target span through **all four edits on 73/96 books**. Status-only readers did so on 7 and 49. On unseen wording the factor readers passed all four target changes on 40 and 25 books, against 29 and 32. The improvement on familiar components repeated across seeds. Transfer to new expressions depended on the fit.

### What still fails

The routing label came from the training curriculum. Composed sentences were marked for the new decision branch, and ordinary rehearsal went to the parent. Some rehearsal sentences also discuss decisions. For example, the plain inventory contains 42 occurrences of “The decision to revoke this notice was reversed” and 70 of its upheld counterpart. Both went into the gate's negative sampling pool. Negative labels therefore do not always mean the sentence lacks an action and an outcome. [Rehearsal wording](data/clock-roles.json) · [Sampling and labels](code/decision_factors_fit.py)

The gate incorrectly routed 421/768 and 406/768 ordinary neighboring sentences into the decision branch on recombined wording. Supplying only the correct gate at inference raised whole-edition accuracy to 350/384 and 349/384. On unseen decision wording, supplying only the correct outcome raised the second seed from 105/384 to 304/384. Supplying the correct action alone gave 102/384. The opening time can therefore be wrong even when the system locates the proposal and recognizes what action it concerns. [Independent component interventions](results/decision-factors-interventions.json)

## Grounded speech

Eighteen recorded requests in two synthetic English voices name a branch and ask about opening, closing or room. Each recording runs against both writing styles. Each style supplies four decisions, a revised value and an empty directory. The three branches have distinct values, and the caller selects the site and field through the normal acoustic path. Revision and text change only at the requested branch. A pass requires the right site, field, source revision, exact span or null, and the spoken value with meridiem or an audible abstention. English Whisper transcribes the actual output PCM. [Caller protocol](code/decision_calls.py)

For one recorded office question, the factor reader at seed 37 said 9:20 a.m. after withdrawal was refused, abstained after withdrawal was approved, and abstained when restoration was refused. After restoration was approved it gave 9:20 a.m. again. A revised document elicited 9:10 a.m., and the empty directory elicited “I don't know.” The matched control spoke the withdrawn time and then abstained on the restored and revised times. [Local call recordings](../../../runs/receptionist-decision-factors-01/named/factors-37/recombined/binding-0-0-af_nova)

| Grounded spoken answers | Parent | Status 37 | Factors 37 | Status 83 | Factors 83 |
|---|---:|---:|---:|---:|---:|
| Unseen decision wording /108 | 65 | 69 | 80 | 66 | 68 |
| Recombined wording /108 | 74 | 52 | 104 | 91 | 103 |
| Callers passing all six recombination conditions /18 | 1 | 0 | 15 | 9 | 14 |
| Stated a value after withdrawal was approved or restoration was refused, recombination /36 | 19 | 18 | 0 | 7 | 0 |

Every reader selected the intended branch, source and revision on all 180 nonempty calls and abstained on all 36 empty calls. Both factor-supervised readers spoke the revised value on 18/18 recombination calls and 12/18 unfamiliar-wording calls. On unfamiliar wording, they also gave unsupported values on 11 and 17 calls respectively. These trials share recordings, vocabulary families and repeated handbook sources. [Parent](results/decision-factors-calls-parent.json) · [Status 37](results/decision-factors-calls-status-37.json) · [Factors 37](results/decision-factors-calls-factors-37.json) · [Status 83](results/decision-factors-calls-status-83.json) · [Factors 83](results/decision-factors-calls-factors-83.json)

### Utterance and prosody

The first factor reader produced 26 distinct speech plans across 216 calls. Whisper's full normalized transcript matched the actual plan on 209 calls. The seven discrepancies transcribed “room” as “ROM” or “RIM” while preserving the room number. Across these recordings, speech conveyed the correct value or abstention on every turn where the selected span was correct.

We compared the rendered PCM for each distinct plan with its same-text Kokoro reference in the single admitted American-English voice. The median sustained speech duration was 0.958 times the reference and the median pitch-contour correlation was 0.694. Encoding and decoding the references through frozen Mimi gave 1.000 and 0.768. Each plan has equal weight in these medians. The silence and leading codec transients are excluded from duration and pitch using the earlier study's three-window activity rule. Candidate 05 remains the output voice. The earlier listener preferred that voice on both room-number comparisons and reported audible roughness. This study collected no new preference rating. [Waveform measurements](results/decision-factors-voice.json) · [Earlier blind listen](results/voice-review-05.json)

### Paced playback with a recorded human caller

The same human telephone recording asked for both hours six times in Chromium. The office identity was supplied. The seed-37 factor reader gave the correct spoken response with both correct source spans on 5/6 editions. The status-only control passed 3/6. The factor reader answered 9:20 a.m. and 4:30 p.m., abstained after withdrawal was approved and after restoration was refused, and gave both times again after restoration. On the revised schedule it selected the new 9:10 a.m. opening span but missed the 10:00 a.m. closing span and said “I don't know.” The empty directory correctly elicited the same abstention. Both runs captured 780 contiguous frames, with zero missing microphone samples, missed playout slots or compute ticks over 80 ms. [Control playout](results/decision-factors-browser-status-37.json) · [Factor-supervised playout](results/decision-factors-browser-factors-37.json)

## Decision

Keep candidate 05 live and both new reader families experimental. The learned action and outcome transferred when familiar components were rearranged. Whole-passage reliability depends on identifying ordinary neighboring facts, and the interpretation of unfamiliar outcomes varied by seed. The next training comparison should put explicit decisions beside ordinary current and withdrawn statements in the same passage. Label decision sentences by their meaning across the whole rehearsal pool. Reserve independently written service notices for evaluation and score the surviving neighboring fact as well as the changed fact. The separate blind voice-quality comparison remains open. [Voice study](minute-curriculum.md)

## Reproduce

Use the local receptionist environment and the [preceding study's assets](authority-attention.md#reproduce). The prior composed-attention reader supplies the frozen weights. The run directory holds resumable optimizer checkpoints, exported readers, per-edition predictions, WAVs and call traces. Run each Chromium replay on an idle GPU.

```bash
pkg=experiments.scaling.receptionist.code
run=runs/receptionist-decision-factors-01
for seed in 37 83; do
  for arm in status factors; do
    python -m "$pkg.decision_factors_fit" "$run" "$arm" "$seed"
    python -m "$pkg.decision_replay" "$run" "$arm-$seed" named
  done
done
python -m "$pkg.decision_calls" "$run" parent
python -m "$pkg.decision_factors_eval" "$run"
python -m "$pkg.decision_factors_audit" "$run"
python -m "$pkg.decision_voice" "$run"
for arm in status-37 factors-37; do
  python -m "$pkg.decision_replay" "$run" "$arm" browser
done
```
