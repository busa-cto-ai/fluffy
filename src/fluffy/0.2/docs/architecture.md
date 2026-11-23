# Speech and text memory in Fluffy 0.2

The audio loop owns the history of the conversation. The application owns the role and decides which sources remain available. At each 80 ms tick the speech policy can consult both. A correction can invalidate a quoted price while the conversation still contains the earlier quote. Whether a trained policy understands that distinction requires a spoken evaluation.

## Lifetimes and readers

| State | Writes and lifetime | Direct neural reader |
| --- | --- | --- |
| Dialogue summary and recent audio K/V | Updated each tick from the two speech streams. The GRU state survives window rollover and semantic revisions. A new session starts empty. Temporal K/V additionally carries bounded status. | Shared causal core, then speech and action |
| Standing role and terminology | Versioned application update. Each field has a separate 128-byte budget. Ordinary tool calls cannot overwrite these fields. | Speech and action |
| Retained passages | Explicit application pin of an eligible READ. Two slots, addressed by scope, source, version and section. Pins survive revision and search-slot reuse. Expiry, revocation or a version change removes eligibility. | Speech, alongside the standing role |
| Working passages | Two most recently accepted distinct READ excerpts, each up to 96 UTF-8 bytes. Revision clears both. | Speech through its own gated read |
| Discovery directory | Eight most recently issued searches per revision, up to 32 candidates each. A SEARCH publishes descriptions. Later unavailability masks a slot in place. | Action gate through search summaries, READ worker through description and section keys |

Pinning can extend a passage lease following revalidation. An application must decide which facts merit that lease. Neither an ordinary read nor repeated model attention promotes a fact. Session reset clears all memory. Continued role or fact retention across sessions requires the application to supply it again. [Session ledger](../fluffy/context.py)

## Tensor contract

One session is one sequence. In the pilot, temporal width is 768, text and codec embedding width is 128, with eight Mimi codebooks of size 2,048. The tests also exercise a smaller model. [Preset](../experiments/pilot.json)

| Operation | Pilot tensor calculation |
| --- | --- |
| Duplex input | User and previous assistant tracks are each integer `[T,8]`. Index a shared `[8×2050,128]` embedding at `2050*b + code[b]`, sum across books and divide by √8. Concatenate the two track vectors in fixed order to form `[T,256]`. Assistant silence is 2048, beginning of session is 2049. |
| Persistent dialogue state | A GRU maps `[1,T,256]` to `[1,T,128]` and carries `[1,1,128]` between chunks. Add its projection, the paired audio projection, status embedding and projected pending-request operation/age features at width 768. |
| Temporal self-attention | Twelve pre-norm residual blocks. Each projects 12 query and four K/V heads of width 64. RoPE rotates adjacent Q/K pairs at absolute audio tick positions. Each query head attends over its own tick and at most 127 earlier ticks in its K/V group. Store at most `[4,127,64]` per K and V per layer. Each block has a 4× GELU feed-forward expansion. Final LayerNorm yields `h[t]`. |
| Speech generation | A two-way activity head and eight 2,048-logit heads read the speech state. A depth GRU consumes each earlier code in the same frame. Training supplies the preceding gold codebook. Inference uses its greedy prediction. Only committed speech or the silence symbol feeds tick t+1. |
| Incoming text | UTF-8 bytes 0–255 and disjoint field markers index a learned text embedding. A shared unidirectional GRU encodes field order. A description summary averages its last state with its mean state, including END. This preserves a direct contribution from an early title when many candidates share a suffix. |
| Excerpt K/V | One row per passage byte. Concatenate that byte's contextual state, readable title summary, source-ID summary and selected section summary. A learned `512→256` projection splits into two 128-wide rows. Metadata that controls authorization stays exact in the runtime. Preview text only enters discovery. |
| Speech cross-attention | For each nonempty bank compute `sigmoid(Gh) ⊙ O(softmax((Qh)Kᵀ/√128) V)`. Add the standing and working contributions to the same underlying `h`. Each bank has its own projections and gate. Softmax spans **all published positions** within that bank. An empty bank contributes zero. |
| Action and arguments | The action branch reads role-only K/V, pending argument summaries in their two request slots, and up to eight search summaries. READ first scores search keys plus relative age, then valid candidate rows within that search, then its allowed sections. SEARCH generates bytes with an autoregressive GRU and a UTF-8 grammar. Candidate scores use shared projections. |

For a READ, the two categorical targets have sizes eight and 32. The packed byte is `(search_id << 5) | doc_slot`; the section is a separate choice. The worker captures the generation, source version and access scope at launch. A later assignment of the same byte cannot redirect an in-flight read. The pilot fixes the scope to the session pack, uses empty filters, defaults to four hits and permits one section per READ. [Policy](../fluffy/model.py) · [Text encoder and publisher](../fluffy/text.py) · [Query grammar](../fluffy/query.py)

## First visible tick

The worker can finish while the user or assistant is speaking. A publisher encodes and packs a complete immutable snapshot off the speech clock. The live session reuses the projected arrays across ticks. Every tick computes a fresh speech query. Bytes near the end of an excerpt are available from the very first eligible tick. Each text GRU position itself has left context.

If a refresh is pending, the session can still read its eligible previous snapshot. If any row in a packed bank becomes unsafe, the session drops that bank until its replacement is ready. It can still use the unchanged role when a pin expires. An encoding status distinguishes validated results awaiting publication. The shared temporal cache has no direct text-content input. Evidence can influence subsequent history through the speech the policy actually commits. [Streaming session](../fluffy/stream.py) · [Teacher-forced replay](../fluffy/trajectory.py)

## Coverage of the research specification

| Section | Exercised in 0.2 | Still to establish |
| --- | --- | --- |
| §3.1 Acoustic input | Real frozen Mimi, separate 24 kHz training tracks, 1,920 samples and eight user codes per tick. | Smaller ingress blocks, synchronized echo control and precision spans for digits and names. |
| §3.2 Shared causal core | Dialogue GRU, RoPE, grouped-query attention and cache rollover on the full pilot dimensions. | Learned long-range reference resolution. The proposed 500M core is a scaling experiment. |
| §3.3 Streaming output | Hierarchical prediction, committed-token feedback, PCM generation and a scripted interruption fade. | Intelligible speech, learned stop decisions and reliable live playout. |
| §3.4 Asynchronous tools | Byte query grammar, masked search/document/section pointers and two concurrent workers over a scoped local catalog. | Learned query relevance, exact acoustic copying, richer filters and real backend timings. |
| §3.5 Evidence memory | Independent standing/working reads, metadata in keys and values, explicit retention and complete snapshot publication. | Accurate spoken grounding under ambiguity, conflicts and freshness changes. |
| §3.6 Ownership and replay | Production stream advances while a worker or publisher is blocked. Superseded results are rejected, and teacher-forced replay agrees with live logits at matched cutoffs. | GPU contention, exact playout acknowledgement and learned distinction between interruption and semantic correction. |

## Behavioral test before advancing

Use a conversation that compares two plans, switches topics past the audio window, then returns to “the cheaper one” after its price changes. Score recovery of the earlier referent, adherence to the role and accuracy of the current authorized price separately. Replay with the dialogue summary reset, the standing bank withheld and the READ changed or delayed. Measure the generated answers and first supported audio tick. Structural results document visibility and causal influence; trained accuracy, GPU tail latency, microphone echo control, negotiated playout and precision-span copying remain open.
