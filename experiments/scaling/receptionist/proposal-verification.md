# Verifying a proposed answer against the caller's request

The previous reader abstained on 25 calls whose handbook contained the requested fact. Its highest-ranked written alternative would have yielded the right reply in 17 cases and a wrong fact in eight. We trained a verifier to decide whether to use that alternative. The weekday, field and proposed evidence are available after a READ. The correct answers and applicable-edition labels are available only during supervision and scoring. [Earlier diagnostic](results/local-rule-proposals.json) · [Study design](data/proposal-verification.json)

## Training and controls

Each fictional handbook has a weekday rule, exceptions and obsolete editions. Four versions show the original schedule, a revision to the requested rule, a deletion of the requested field, and a deletion of a different field. The obsolete copy survives the deletion. We generated 384 training, 64 calibration and 96 development books. Each version supplies 15 weekday–field requests. Development uses six held-out pairs of edition descriptions and its own inventory of times and room numbers. [Generator](code/proposal_data.py)

Both heads learned from the same 6,000 minibatches to accept the frozen reader's top span when its token boundaries match the applicable fact. Training includes incorrect spans that would produce plausible answers. The smaller head receives four scores describing support, sentence competition and the two span boundaries. The larger head also receives the winning sentence representation, its difference from the runner-up's key, and the proposed start and end token representations. The weekday and field select the output. The training run fixed the sentence ranking, token boundaries, frozen ModernBERT, voice and context limits. [Verifier](code/proposal_verifier.py) · [Checkpointed trainer](code/proposal_fit.py)

Threshold selection used calibration alone. It maximized correct supported values subject to two ceilings from the parent reader, one on all wrong factual answers and one on wrong facts for missing requests. A scalar threshold on the parent's existing margin selected its original cutoff.

## Written results

| Reader | Trainable parameters in this fit | Correct values / 4,308 supported | Wrong facts / 5,760 requests | Wrong facts / 1,452 missing | Target correct on all four edits / 96 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 0 | 2,094 | 760 | 77 | 24 |
| Confidence scores | 1,935 | 1,833 | 338 | 43 | 24 |
| Scores and proposed span | 112,719 | 2,375 | 728 | 65 | 20 |

The span-aware head recovered 678 correct values behind parent abstentions and suppressed 397 correct answers the parent would have given. The net gain was 281. A paired bootstrap resampling whole handbooks gave a 95% interval of approximately +91 to +463 correct values. The corresponding interval for the change of −32 wrong facts was −110 to +44. These intervals describe variation across generated books at one training seed. [Written scorecard](results/proposal-verification-written.json) · [Paired analysis](results/proposal-verification-audit.json)

The edited field exposes a different failure. With that field removed, the span-aware head gave a wrong fact on 19/96 target requests versus 15/96 for its parent. It preserved six fewer exact spans on 720 ordinary requests from an earlier calibration set. A READ containing other plausible values remains a harder abstention test than an empty catalogue. [Targeted changes and retention controls](results/proposal-verification-audit.json)

## What the caller hears

We recorded 24 new questions with two held-out American-English input voices. The 48 WAVs each ran against the four edits and an empty catalogue. Each reader ran 240 calls through the same acoustic listener, SEARCH/READ runtime and candidate 05 voice. All three opened the intended source and version on all 192 populated calls. Whisper small.en scored the generated audio. The 24 scripts share a question pattern and cover opening hours, closing hours and room numbers. [Caller manifest](../../../datasets/receptionist-v1/development-proposal.jsonl) · [Matched spoken outcomes](results/proposal-verification-spoken.json)

| Reader | Correct spoken reply / 144 supported | Spoken abstention after targeted deletion / 48 | Spoken abstention with empty catalogue / 48 | Correct on all four edits / 48 recordings |
| --- | ---: | ---: | ---: | ---: |
| Parent | 53 | 34 | 48 | 9 |
| Confidence scores | 46 | 36 | 48 | 8 |
| Scores and proposed span | 56 | 33 | 48 | 9 |

The span-aware reader raised correct spoken answers after revision from 15/48 to 21/48 and lowered correct answers after an unrelated deletion from 19/48 to 14/48. It planned 64/144 correct supported replies, of which Whisper recovered 56 in full. On the 111 supported calls with all request slots and the source correct, it spoke 55 correct answers against the parent's 52. Resampling the 24 scripts with both voices together gives a 95% interval of −12 to +19 for the overall difference of three spoken answers. [Caller-level results](results/proposal-verification-spoken.json)

The input recordings exposed a separate listener error. Whisper transcribed all 48 caller questions exactly after normalization. Fluffy recognized the site and field on every recording. It recognized the weekday on 24/24 questions from `am_adam` and 13/24 from `af_sarah`. Both voices spoke the same scripts. Future reader evaluations should report correct-request trials alongside end-to-end calls, and listener evaluation should count errors by speaker. [Independent input transcription and listener decisions](results/proposal-verification-callers.json)

On the earlier panel that motivated training, the span-aware reader recovered 16/25 previously missed spoken answers and introduced four wrong facts among those 25. Across all 72 supported calls it improved from 35 to 47 correct spoken replies, retaining 24/24 missing-field and 24/24 empty-catalogue abstentions. These are reused diagnostic questions. The fresh recordings provide the transfer check. [Diagnostic replay](results/proposal-verification-previous.json)

The study supports training on the proposed value to recover some missed answers. It gives insufficient evidence for promoting this reader. A useful next comparison would let the reader reconsider a competing span and train it on paired edits where deleting the requested field changes the answer to “I don't know.” Track correct spoken facts, incorrect factual replies and abstentions separately on new callers.

## Reproduction

Run from the repository root with the study's local speech and ModernBERT dependencies. The first command uses the Kokoro teacher environment. Training saves optimizer, head and minibatch generator state every 500 updates. The review stores the caller and output hashes, source revisions, selected spans and Whisper transcripts beside the generated WAVs.

```bash
run=runs/receptionist-proposal-verifier-01
pkg=experiments.scaling.receptionist.code
python -m "$pkg.proposal_data"
python -m "$pkg.proposal_fit" "$run"
python -m "$pkg.proposal_audit" "$run"
for arm in parent confidence span; do
  python -m "$pkg.proposal_audio" "$run" "$arm"
done
for arm in confidence span; do
  python -m "$pkg.proposal_audio" "$run" "$arm" --previous
done
python -m "$pkg.proposal_audio" "$run" callers
python -m "$pkg.proposal_audio" "$run" summary
python -m "$pkg.proposal_audio" "$run" summary --previous
```
