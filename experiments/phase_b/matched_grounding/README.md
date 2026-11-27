# Matched grounding study

## Protocol fixed before fitting

The primary contrast changes when a passage is compressed. Both arms use identical frozen BERT-Tiny states, width, parameter count, initialization, answer-only labels, acoustic inputs, training batches and single English output voice. The pooled arm learns a query-independent attention summary at publication. The token arm retains keys and values and pools with the spoken question at read time. Both receive the question in the final answer head.

Use Monday and Friday office hours, seven and eleven, both hour assignments and both sentence orders. Question wording families, passage wording families and the acoustic probe's speakers are disjoint between training and primary test. Report counts of distinct speakers, recordings and passages separately from crossed trials. Single-day and unrelated passages test abstention. Record all three seeds (17, 29, 43). Do not select a seed on test accuracy. Score the frozen speaker's generated PCM with independent English Whisper and a fixed fact parser. Count ambiguous transcriptions as errors.

Consider promotion only if token accuracy improves for every seed, the paired gain is positive across held-out question and passage families, and cached read p99 fits within 8 ms of the 80 ms tick. Report publication time, cached bytes and actual speech timing separately. A tie needs an equivalence margin of five percentage points. An inconclusive result leaves the policy unchanged.

The subsequent source comparison uses seed 17 with the promoted reader or, absent promotion, the pooled reader as a prespecified diagnostic. Hold the spoken question, candidate descriptions, bodies, voice, reader and query decoder fixed. Compare Fluffy's SEARCH then learned READ pointer with one backend call that ranks descriptions and returns the winning authorized passage, plus opening the first lexical hit. Include archive-only and empty packs. Report source selection, abstention, spoken fact, tool calls and cost. Source-only and passage-only interventions are distinct.

An external reader comparison supplies the identical passage and recording to the released MoshiRAG model. It measures the released system on this finite English task. Only observed, identically scored audio can support a system comparison. Architectural attribution comes from the matched Fluffy arms.

## Matched system replay

Before the external run, freeze 48 paired trials. Each of the 24 held-out recordings receives both hour assignments. Use its question-family index to choose the passage family and alternate sentence order by wording. Supply the same complete passage to each model at the fourth quiet frame after the last active frame. Feed the original audio followed by silence. Score only the generated six seconds starting with release, using Whisper and the same unique-fact parser. A response mentioning both hours is ambiguous under this scorer. Report raw transcripts. The reference encoders can precompute the immutable passages so reference acquisition cannot determine an arm's score. This measures supplied-evidence performance on a closed domain. MoshiRAG retains its released speech generator and native successive-vector injection. Use seed 17 for both Fluffy readers and reset MoshiRAG's random seed for paired document interventions. Runtime timings below are offline measurements on the laptop.

Withhold the passage in a separate MoshiRAG control. Render both members of every pair using the same input and sampling seed, and compare their output WAV hashes. With the passage withheld, a reproducible answer can be correct for at most one of the two opposite assignments. In the grounded trial, compare pre-release PCM hashes with this control to check that the intervention starts at the scheduled tick. Report per-case accuracy and the number of recordings for which both counterfactuals were correct. The latter requires responding to the changed binding. Only the grounded run enters the system comparison.

For a secondary check of the fixed parser, review the distinct question-day/transcript combinations across all three grounded systems, with the passage, expected answer, system label and correctness hidden. Record the opening hour that the transcript explicitly assigns to the requested day. Accept an unqualified single opening hour or an explicit day-to-hour binding. An unfinished number, conflicting answers or two hours without a clear assignment receives no credit. This checks how the scoring rule treats free-form wording within the original six-second window.

## Reproduce on the laptop

From the repository root, use the existing Mimi environment with PyTorch, the pinned local BERT-Tiny, Whisper small.en, and the B2–B4 checkpoints. The audio and replay steps use CUDA. The reader and retrieval fits run on one CPU thread. The scripts regenerate WAVs and tensors in the ignored `work/matched-grounding/` directory. Admission verifies regenerated recordings against the registered English input hashes.

```bash
PY="$HOME/.cache/uv/environments-v2/mimi-probe-efd9561d898eb238/bin/python"
export PYTHONPATH=.:work/b1-laptop-deps HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
M=experiments.phase_b.matched_grounding.code
"$PY" -m "$M.audio" generate
"$PY" -m "$M.audio" fit
"$PY" -m "$M.readers"
"$PY" -m "$M.score"
"$PY" -m "$M.retrieval"
"$PY" -m "$M.panel"
"$PY" -m "$M.replay"
"$PY" -m "$M.audit"
```

The external harness uses the release's Mimi, LMGen, ARC reference encoder and streaming-sum queue. It replaces the retrieval trigger and backend with the common publication schedule. Precompute ARC embeddings in one process and load the speech checkpoint in a second to fit both stages on the laptop. The smoke command exercises the unconditioned speech path.

```bash
export PYTHONPATH=work/moshirag/moshi:work/moshirag-deps:work/b1-laptop-deps:.
export NO_TORCH_COMPILE=1
"$PY" -m "$M.moshirag" smoke
"$PY" -m "$M.moshirag" no-reference
PYTHONPATH=.:work/b1-laptop-deps "$PY" -m "$M.moshirag" score-no-reference
"$PY" -m "$M.moshirag" references
"$PY" -m "$M.moshirag" generate
PYTHONPATH=.:work/b1-laptop-deps "$PY" -m "$M.moshirag" score
PYTHONPATH=.:work/b1-laptop-deps "$PY" -m "$M.compare"
```

With access approved for the Meta repository, the following command obtains the four tokenizer/configuration files with the local Hugging Face login. No Llama language-model weights are needed.

```bash
env HF_HUB_OFFLINE=0 hf download meta-llama/Llama-3.2-3B-Instruct \
  --revision 0cb88a4f764b7a12671c53f0838cd831a0843b95 \
  --include tokenizer.json tokenizer_config.json special_tokens_map.json config.json \
  --local-dir work/moshirag-assets/llama-tokenizer
```

Use the pinned Kyutai checkout under `work/moshirag` and its CUDA-compatible xFormers wheel. The harness expects the verified PyTorch speech checkpoint and config at `work/moshirag-assets/{model.safetensors,config.json}`, the verified ARC checkpoint at `work/moshirag-assets/arc.safetensors`, and Meta's authorized tokenizer directory at `work/moshirag-assets/llama-tokenizer`. The existing Mimi and SentencePiece files match the released digests. [Software revision and tokenizer pins](data/external-release.json) · [Verified weight sizes and digests](results/external-assets.json) · [Official MoshiRAG release](https://github.com/kyutai-labs/moshi-rag)

## Results

On competing facts each seed saw the same 24 held-out question WAVs crossed with 24 held-out passages. Two synthetic speakers each asked six question forms about two days. Six passage forms each appeared under two hour assignments and both sentence orders. The 576 paired outcomes per seed share these inputs. Two English speakers and eight other question forms trained the acoustic probe, which correctly identified the day on 24/24 held-out recordings. Both reader heads trained for 650 updates of 48 trials and had 63,651 trainable parameters apiece.

| Training seed | Token K/V correct | Pooled correct | Difference in percentage points |
|---|---:|---:|---:|
| 17 | 526/576 | 576/576 | −8.7 |
| 29 | 576/576 | 576/576 | 0.0 |
| 43 | 576/576 | 564/576 | +2.1 |

Mean token advantage was −2.2 points. An exploratory crossed bootstrap resampling seed, speaker, question family and passage family gave a 95% interval of −11.5 to +2.8 points. The small numbers of seeds and synthetic voices limit that interval. It crosses zero and extends outside the five-point equivalence band. The pooled vector used 192 bytes per passage. Median token storage across the mixed timing sample was 4,813 bytes including the mask. Both cached-read p99s stayed below 0.4 ms. Publication includes BERT and projections. A cold output timing exceeded 80 ms. The six-second PCM replay measures combined per-tick computation separately from a browser or network deadline. [Accuracy and controls](results/reader-score.json) · [Single-thread timings](results/reader-cost.json) · [Audio and Whisper checks](results/audio.json)

For retrieval, all three description-aware approaches chose the current edition on 576/576 answerable trials, abstained on 168/168 archive-only or empty trials and produced the expected spoken fact throughout. Rank one chose 288/576 correct sources. The released pointer inside the two-call protocol and the same pointer inside a one-call backend yielded identical choices. The independent lexical ranker learned edition words from the original B4 training descriptions and required the query terms in the title. With a single worker thread per arm, median elapsed time from request to encoded answer bank or abstention was 4.1 ms for the lexical ranker and 9.7 ms for two calls. Both had access to identical authorized candidates and previews. Tool execution time excludes the acoustic probe, generated speech and real-world network delays. The corpus contains three new title variants with familiar edition words. This panel tests lexical edition selection and source binding. [Source and spoken scores](results/retrieval-score.json) · [Paired predictions](results/retrieval-predictions.csv)

The large factorial scores use one independently synthesized and transcribed waveform for each of three deterministic output units. The paired external panel separately generates actual input-conditioned PCM for every recording and passage in both Fluffy arms. [Per-trial PCM hashes and transcripts](results/replay-trials.jsonl) · [Factorial reader predictions by test passage index](results/reader-predictions.csv) · [Passage order](data/test-passages.jsonl)

On the separate 48-case panel, seed 17 produced the expected spoken fact in 48/48 pooled and 42/48 token replays. Two pooled-arm compute ticks and one token-arm compute tick exceeded 80 ms out of 5,290 per arm. Each measured loop included streaming input and neural output where active. This is an offline deadline check. With the passage withheld, the released MoshiRAG model generated all 48 six-second answers. Holding the input and seed fixed produced byte-identical WAVs in all 24 pairs. The prespecified Whisper fact parser credited 0/48 assigned hours. The native retrieval signal occurred in 46/48 renders, but the control supplied no result. Access to the official Meta tokenizer was approved on 26 November. [Withheld control](results/moshirag-no-reference-score.json) · [Transcripts and output digests](results/moshirag-no-reference-trials.jsonl)

### Released MoshiRAG on the same supplied passages

The official ARC encoder produced 12 distinct reference tensors covering all trial texts. Each supplied four or five successive 4,096-dimensional vectors. The 48 grounded renders matched their withheld counterparts byte for byte before publication. Across the 24 swapped pairs, every grounded pair produced different post-release PCM. The native retrieval trigger was logged, while the harness controlled delivery and supplied the same passage texts and six-second window as Fluffy. MoshiRAG exceeded the 80 ms compute budget on 4 of 5,290 warmed ticks. The Fluffy replay includes cold start, so these counts measure each run under its own startup conditions. [Reference encoder output](results/moshirag-reference.json) · [Grounded control checks](results/moshirag-score.json)

| System on the 48 grounded trials | Fixed fact parser | Both assignments correct by fixed parser | Requested-day transcript review |
|---|---:|---:|---:|
| Fluffy pooled, seed 17 | 48/48 | 24/24 | 48/48 |
| Fluffy token K/V, seed 17 | 42/48 | 20/24 | 42/48 |
| Released MoshiRAG, zero-shot | 8/48 | 0/24 | 25/48 |

The secondary review used 53 distinct day/transcript combinations across the three systems. Codex interpreted the transcript with expected answers, passage and arm labels withheld. Nineteen MoshiRAG answers gained credit and two lost it. One correct response gave Friday at seven and Monday at eleven in reply to a Monday question. The fixed parser rejected it because it contained two target hours. A free-form response can also mention the expected hour for another day. Review labels can be joined to the masked rows printed by `python -m experiments.phase_b.matched_grounding.code.compare --review-sheet`. This secondary score uses a single model-assisted reviewer. It measures the requested hour within the window, with no judgment of voice quality or facts spoken after the cutoff. [Paired scores](results/system-comparison.json) · [Grounded transcripts and PCM hashes](results/moshirag-trials.jsonl) · [Masked review labels](results/transcript-interpretations.json)

The Fluffy speaker generates three task-specific responses. MoshiRAG generates unrestricted speech without training on these schedules. These results compare systems on this closed English panel. The within-Fluffy contrast controls supervision and answer space.

An implementation audit found different attention temperatures in the first pooled and token fit. The table reports a full rerun with identical inverse-square-root scaling, original seeds and the original split. This was a protocol correction after inspecting the first scores. A fresh sealed panel would provide independent confirmation. The comparison supports using the pooled reader as the inexpensive reference for the next experiment. A reason to add token access to the shared speech Transformer would be a reproducible advantage as the number and variety of independent bindings per passage grows.
