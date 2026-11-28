# Learning opening and closing times together

One recorded telephone caller asked for the complete office hours. After the visitor and telephone ranges changed places, the old pointer discarded the visitor closing time before the verifier could inspect it. On the preceding edition it had discarded the opening time. This study compares independent field selection with joint selection over the complete passage. Candidate 05 supplies the same single English voice throughout. [Previous browser trace](results/service-entailment-browser-pointer.json) · [Prospective design and acceptance criteria](data/joint-hours.json)

## What changed in the reader

The frozen ModernBERT encoder processes the complete READ. For each explicit clock the new head sees the contextual embeddings of its tokens, line and neighboring tokens, the original clock-pointer scores, and where weekday mentions occur. An English weekday range expands to its constituent days. A shared learned head determines whether the clock applies to the requested weekday and walk-in service. The caller still determines the branch, weekday and field through the speech path, except in telephone tests explicitly supplying the office identity. Room numbers and books routed to the earlier model retain their previous reader. [Token and pair scoring](code/joint_hours.py) · [Reader loading](code/evidence.py)

For a passage with *n* clocks, the independent reader has two sets of *n* + 1 choices per weekday. The extra choice leaves a field unknown. The paired reader adds a learned opening–closing compatibility score and a learned bias for signed occurrence distance. It considers every ordered pair, including either or both fields unknown. Both requests reuse one decoded pair from the same READ. The paired head adds 3,129 trainable parameters to the independent head's 303,202. A third comparison takes the paired checkpoint and reapplies the old pointer's abstentions and two-candidate limit at inference. Its predictions isolate the cost of discarded candidates with the weights held fixed.

## Training and evaluation

The two heads use identical 32-document minibatches for each seed. Training ran 8,000 AdamW updates per fit, checkpointing the optimizer every 500. The 3,840 generated English passages teach ordinary schedules, changes in availability and revisions that exchange service labels while retaining the printed clocks. Every weekday has separate opening and closing occurrence labels. Training includes equal numeric values at distinct offsets, partial information and reversed field order. The 480 held-out generated examples contain 479 distinct texts and share no text with training. Seven additional publishers were reserved before fitting. Their 20 opening and closing requests form ten day-level pairs with ten supported and ten unsupported fields. Earlier public panels are retention checks. [Generator](code/joint_data.py) · [Training](code/joint_fit.py) · [Reserved English excerpts and sources](../../../datasets/receptionist-v1/joint-hours-confirmation.json)

## What transferred from generated schedules

| Reader, seeds 37 / 83 | Entirely correct generated schedules (480) | Correct supported occurrences, seven new publishers (10) | Abstentions on unsupported requests, new publishers (10) | Supported occurrences on earlier raw notices (25) |
| --- | ---: | ---: | ---: | ---: |
| Original pointer | — | 5 | 4 | 20 |
| Independent fields, complete list | 364 / 373 | 8 / 8 | 0 / 0 | 18 / 18 |
| Joint fields, complete list | 405 / 401 | 8 / 7 | 0 / 0 | 16 / 16 |
| Joint weights, old candidate limit | 298 / 297 | 4 / 3 | 4 / 4 | 16 / 16 |

The paired loss improved full-document accuracy over independent training on generated schedules at both seeds. On published prose the independent head equaled or exceeded the paired head. Both full-list readers recovered 12/14 supported fields on the earlier service eligibility panel and retained all 28 supported fields on the six-publisher schedule panel. Both also offered clock values on every unsupported request in the new reserve. These results fail the registered transfer criteria. [Written panel and source checks](results/joint-hours-written.json) · [Independent fit](results/joint-hours-fit-independent-37.json) · [Paired fit](results/joint-hours-fit-joint-37.json)

The Monona text includes both building and curbside service. The paired reader recovered the closing time for Tuesday that the original pointer had excluded. At St. Clair Shores the building was closed during the notice period and the listed times applied only to curbside pickup. Both full-list readers accepted those times for walk-in visitors. Basingstoke and West Lindsey each listed the same numeric hours for two services. At seed 37 the paired reader selected the correct reception occurrences for Basingstoke but the telephone occurrences for West Lindsey. Word-perfect speech can conceal this kind of source error. [Occurrence-by-occurrence decisions](../../../runs/receptionist-joint-hours-01/written.json) · [Monona hours](https://www.mononalibrary.org/hours) · [St. Clair Shores archived notice](https://www.scsmi.net/DocumentCenter/View/10930/Current-Library-Newsletter)

## Duplex playout

The same human office-hours recording played against five directory states. Both complete-list readers now spoke both times under the two swapped service labels, abstained for telephone-only and empty evidence, and gave the revised 11 a.m.–3 p.m. range. Each passed 5/5 turns. Reimposing the old candidate list on the trained paired weights reproduced both omissions and scored 3/5. This intervention attributes the browser recovery to making discarded clocks eligible. Independent scoring also recovered both turns. Each run delivered 651 continuous frames with zero missing microphone samples and zero missed playout slots. One audio tick exceeded 80 ms for the complete paired reader. The office identity was supplied and the model inferred Wednesday. [Paired playout](results/joint-hours-browser-joint-37.json) · [Independent playout](results/joint-hours-browser-independent-37.json) · [Same paired weights with the old shortlist](results/joint-hours-browser-limited-37.json)

Across 42 distinct human telephone callers, the complete paired reader passed all five editions for 21 callers with the office supplied and two with the branch inferred. The earlier pointer passed none with the office supplied. A visit/phone contrast then found that ten of 16 pairs reached the same reader input. The [scaling appendix](../../../archived/Fluffy_Scaling_Study.md) reports the subsequent acoustic-query fits, matched output-waveform trials and voice measurements. [Supplied office](results/joint-hours-human-office-supplied-joint-37.json) · [Native routing](results/joint-hours-human-native-joint-37.json) · [Acoustic query probe](results/joint-hours-service-query.json)

## Reproduction

Use the repository's local receptionist PyTorch environment and the trained reader from the [clock-range study](clock-ranges.md). Chromium playback also requires the project's Playwright installation. Run from the repository root.

```bash
run=runs/receptionist-joint-hours-01
pkg=experiments.scaling.receptionist.code
python -m "$pkg.joint_bank" "$run"
python -m "$pkg.joint_fit" "$run"
python -m "$pkg.joint_eval" "$run" written
python -m "$pkg.joint_eval" "$run" calls
python -m "$pkg.joint_eval" "$run" audit
python -m "$pkg.joint_eval" "$run" browser --arms joint-37 independent-37 limited-37
python -m "$pkg.joint_eval" "$run" human --arms pointer joint-37
python -m "$pkg.joint_eval" "$run" human --native --arms joint-37
python -m "$pkg.joint_voice" "$run"
```
