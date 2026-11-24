# Retargetable Speech-Native Models with Asynchronous Tool Grounding

**Consolidated technical whitepaper and architecture specification**  
**Version:** 0.2 — research working draft  
**Date:** 16 November 2026  
**Scope:** End-to-end, full-duplex, single-language speech models with read-only search and document retrieval  
**Target:** Approximately 1 billion *total deployed neural parameters*, one assistant output voice

> **Research status and convention.** This document consolidates the original v0.1 whitepaper and subsequent architecture, training, and data-design discussions. It deliberately distinguishes a **settled design direction** from an **unvalidated hypothesis**, a **proposed engineering budget**, and an **empirical result reported by another researcher**. No performance claim for the proposed 1B system has yet been demonstrated.

## Executive summary

We propose a family of small, retargetable **speech-native, tool-grounded** models. A model continuously receives user audio and asynchronous structured tool results. It continuously produces assistant audio (including silence) and occasionally emits one of two restricted symbolic operations: `SEARCH` or `READ`. The model is intended to work in procurement, logistics, delivery, food processing, project coordination, personal scheduling, and other document- or information-intensive domains. Maritime communication is one potential application, **not** the defining architecture or training distribution.

The architectural choice is **one shared causal policy core with modality-specific modules**, rather than two complete speech/text reasoning networks or a monolithic sequence that interleaves all audio and text tokens. The speech pathway and the structured-query pathway operate independently from the same evolving state. Query decoding and external retrieval never block real-time audio processing. Retrieved text enters a bounded evidence memory and is accessed by gated cross-attention; it is not appended wholesale to a constantly growing audio-token sequence.

We pursue a deliberately asymmetric voice design: **many input speakers, one assistant output speaker**. The incoming acoustic encoder must tolerate diverse accents, ages, microphones, background noise, and speech styles, but the output decoder need only learn one consented, high-quality voice. A neural codec, acoustic encoder, causal policy core, streaming audio decoder, evidence encoder, and tool/precision heads all count toward the approximately 1B-parameter neural target. External search indexes and neural embedding services, if used, must be disclosed separately in system-level performance and cost accounting.

Training should be **predominantly self-supervised but not exclusively so**. A provisional allocation is 60–70% of accelerator training compute for label-free codec, predictive-acoustic, and audio-token objectives, with the remaining 30–40% for speech–text alignment, exact phonetic supervision, single-voice generation, search/read trajectories, full-duplex behavior, and tool-execution feedback. 

JEPA is a *latent prediction objective*, not a synonym for jointly matching phonemes and transcripts. We propose three complementary representation losses: causal Audio-JEPA, semantic speech–text alignment, and high-resolution phonetic/character supervision.

The most important new dataset will be a **timestamped, dual-audio-stream corpus of conversation and tool events**: user audio, assistant audio, search/read actions, result arrival times, source evidence, cancellations or corrections, interruptions, and observed outcomes. Existing unlabeled audio corpora are abundant; authentic asynchronous speech-and-tool interaction data are not. 

The principal research question is whether a genuinely small, integrated neural model can exploit this training structure to achieve useful task quality, latency, memory, and energy efficiency versus an optimized ASR–LLM–TTS cascade using the same tools.

---

## 1. Problem definition and boundaries

### 1.1 Core hypothesis

A useful operational voice assistant may not need the open-ended textual generation breadth of a large general-purpose LLM. It may instead need a reusable set of skills:

1. Listen to ongoing speech, including repairs, hesitations, interruptions, and overlapping utterances.
2. Maintain a causal dialogue state without mandatory turn segmentation.
3. Recognize when current information is insufficient.
4. Construct precise, validated search or read requests from spoken language.
5. Incorporate returned, provenance-bearing evidence without stopping the conversation.
6. Respond in natural, uninterrupted speech while distinguishing fact from uncertainty.

The model's reusable intelligence should reside in **spoken interaction, evidence selection, clarification, and grounding**. Domain-specific facts should remain in searchable sources, not be exhaustively memorized in the neural weights.

### 1.2 External interface

| Channel | Input to model | Output from model | Temporal semantics |
|---|---|---|---|
| Audio | Continuous microphone signal or compressed acoustic frames; optionally playback-reference metadata | Streaming codec frames, including silence | Always active; full-duplex; interruptible |
| Tools | Typed results, excerpts, source IDs, versions, failures, and completion events | `SEARCH` and `READ` requests with constrained arguments | Asynchronous, correlated, cancellable/ignorable |

**The runtime does not require a transcript for ordinary dialogue.** Text remains legitimate as a search-query string, a document/evidence representation, a tool argument, or an optional debugging/evaluation artifact. The prohibition is on a compulsory `ASR → text LLM → TTS` inference pipeline and unrestricted **text output**.

### 1.3 In scope for the first model

- One spoken language (English initially) and one fixed assistant voice.
- Diverse incoming speakers and acoustic conditions.
- Continuous microphone input, full-duplex listening/speaking, silence prediction, backchannels, barge-in, corrections, and overlap.
- Read-only web/document search and reading identifiable sections.
- Evidence-grounded spoken answers, clarification, and uncertainty handling.
- Configurable knowledge, tool, terminology, and evaluation packs by domain.
- Optional transcripts for supervision, diagnostics, and benchmarking, but **not** as an inference dependency.

### 1.4 Out of scope initially

Purchases, updates to inventory or calendars, outbound messages, payments, actuator control, unrestricted web browsing, unbounded autonomous workflows, and safety-certified operation. A read-only scheduling assistant may *inspect* authorized calendar records but cannot create or move events in the first prototype.

---

## 2. Architecture 

### Shared policy, specialized modules

1) Streaming acoustic encoder
2) shared causal core
3) separate audio and constrained tool decoders
4) independent evidence encoder

Observations:
- Shared intelligence with independent real-time and symbolic execution
- Careful scheduling, state management, and multi-objective training required


### 2.1 What “end-to-end” means here

The deployed neural pathway directly maps **streaming speech and tool observations** to **streaming speech and structured tool actions**. It has no mandatory transcript or external reasoning model between listening and speaking.

This does **not** mean the public web search engine, permission checks, document store, or external API is differentiable. Neural components can be jointly trained on recorded tool trajectories and optimized using execution feedback; the external tools remain discrete system boundaries.

### 2.2 Nonnegotiable invariants

1. Audio processing cannot block on tool decoding or network I/O.
2. Tool calls do not require the main causal transformer to stop and autoregressively generate a text sequence.
3. The microphone is processed even while the assistant speaks; no fixed end-of-turn threshold controls the neural loop.
4. Search-result text does not consume an unbounded fraction of the audio transformer's sequential context.
5. Search/read arguments are typed, validated, permission-bounded, and correlated with the context in which they were issued.
6. The model may emit silence while waiting. **Continuous interaction is not continuous talking.**

---

## 3. Complete end-to-end system

**Executable pilot.** The Fluffy 0.2 engineering baseline instantiates the pathways below at smaller dimensions. Its versioned contract describes speech history, standing role and retained facts, working evidence and their tensor operations. Pilot architecture (`git show fluffy-v0.2:src/fluffy/0.2/docs/architecture.md`) · Structural results (`git show fluffy-v0.2:src/fluffy/0.2/evals/context-01/report.json`)

```mermaid
flowchart TD
    MIC["Microphone / audio capture"] --> AEC["Echo control and acoustic buffering"]
    SPK -->|"Time-aligned playback reference"| AEC
    AEC --> ENC["Causal acoustic encoder"]
    ENC --> PREC["Bounded time-indexed precision features"]
    ENC --> CORE["Shared causal policy core"]
    OWN["Previous assistant audio tokens"] --> CORE
    CORE --> READOUT["Gated evidence read or pass-through"]
    READOUT --> SPEECH["Streaming audio-code decoder"]
    SPEECH --> VOC["Neural codec / vocoder"]
    VOC --> SPK["Speaker / audio transport"]
    SPEECH --> OWN
    CORE --> GATE["Tool-action gate"]
    GATE -->|"Launch with immutable state snapshot"| QUERY["Asynchronous constrained query decoder"]
    PREC -->|"Selected spans from the same revision"| QUERY
    QUERY --> API["Validated SEARCH / READ runtime"]
    API --> STATUS["Versioned tool-status snapshot"]
    STATUS -.->|"Available at tick boundary"| CORE
    API --> TEXT["Evidence text encoder"]
    TEXT --> MEM["Bounded evidence memory"]
    MEM -.->|"Published keys and values"| READOUT
```

The diagram shows the proposed first placement of the evidence read at the shared core's output on the speech branch. The audio scheduler, tool worker, and evidence-memory updater execute independently. Speech and action share a causal dialogue state.

**Tick boundary.** Let \(t\) denote one policy tick on the session clock. The audio loop advances from available user audio and committed assistant output through \(t-1\). It can sample the latest published tool status and evidence without waiting for a newer version. A publication after the tick cutoff first becomes eligible at the following tick. Every tick produces an audio decision, including silence, and may independently produce a tool event. This contract applies during overlap, during a lookup, and during training replay.

### 3.1 Acoustic input path

The proposed reference configuration uses 24 kHz PCM input, ~20 ms ingress blocks, and a low-rate neural representation near **12.5 frames/s**, or one semantic frame every ~80 ms. The frame rate is inspired by Mimi/Moshi, not a frozen requirement [1].

The input side contains:

- Causal convolutions and/or streaming Conformer/Transformer layers for phonetic and semantic acoustic features.
- A low-rate representation suitable for the shared policy core.
- A **high-resolution, short-lived acoustic precision buffer**, keyed by time span, for IDs, names, dates, digits, amounts, and corrections.
- The playback reference or recent assistant audio needed to distinguish actual user speech from acoustic feedback; an explicit acoustic echo cancellation stage should precede model inference where appropriate.

The input speech representation is **not required to be a sequence of transcript tokens**. Approximate design tensor:

\[
a_t = E_{\mathrm{audio}}(x_{\leq t}) \in \mathbb{R}^{1536}
\]

Here \(t\) is the low-rate causal audio step, not a completed human speaking turn.

### 3.2 Shared causal policy core

Start with an approximately **500M-parameter causal transformer**, provisionally 16–18 layers, width near 1536, grouped-query attention, a bounded sliding-window cache, and compact longer-lived recurrent/session memory. These are research sizing choices, not optimized dimensions.

At each step the core conditions on current user acoustics, already emitted assistant acoustics, prior dialogue state, permitted tool status, and evidence memory:

\[
h_t = F_\theta\bigl(a_t,\,\hat y_{t-1},\,h_{<t},\,M_t,\,s_t\bigr)
\]

Here \(M_t\) and \(s_t\) denote the evidence and tool status already visible at the tick cutoff. The equation describes the information the policy can use. Empty memory and a pending request are valid inputs for arbitrarily many consecutive audio ticks.

**One shared intelligence, several heads:** the interaction/speech head, audio-token generator, tool-action gate, and query decoder all learn from the same evolving semantics. This is not a Siamese speech and text inference pair.

### 3.3 Streaming speech output

The output head predicts one low-rate audio frame at a time, including a silence/no-speech alternative. A hierarchical decoder predicts a semantic or primary codec code and then residual codebooks or grouped acoustic details:

\[
h_t \rightarrow c_t^{(1)} \rightarrow \{c_t^{(2)},\ldots,c_t^{(K)}\}
\]

The neural vocoder converts codec tokens into waveform segments. Recent emitted tokens are fed back to the policy core so that it knows what it has said and can model overlap, interruption, and recovery. The playback buffer should remain short enough that the system can stop or redirect generated speech promptly; an interrupted waveform should be faded or otherwise terminated cleanly by the audio runtime.

The model must learn *silence, listening, acknowledgment, continuation, and redirection*. It should not invent factual answers merely to avoid dead air while retrieval is pending.

### 3.4 Asynchronous tool-action pathway

The policy core emits a tool gate or event. If search is warranted, a **small constrained autoregressive query decoder** receives a snapshot of the relevant state and acoustic precision spans. It generates only permitted schema tokens and the short string arguments needed for search/read. It must be scheduled separately from real-time speech inference.

Minimal initial tool language:

```text
SEARCH(scope, query, filters, limit)
READ(source_id, section, window)
```

Illustrative request:

```json
{
  "op": "SEARCH",
  "scope": "logistics",
  "query": "shipment A148 Rotterdam latest status",
  "filters": {"source_type": "tracking_record"},
  "limit": 3
}
```

Illustrative follow-up:

```json
{"op":"READ","source_id":"shipment_A148","section":"latest_events","window":3}
```

Operation names, scopes, filters, query lengths, source identifiers, and access rights are validated **outside** the model. The runtime generates correlation IDs and records the conversation revision/epoch. For query strings the model can use a byte/subword decoder; for known document IDs it can choose references returned by earlier searches. A precision head can attend to preserved acoustic spans to copy or verify exact spoken identifiers.

**Critical implementation rule:** query generation must not serialize 20–50 text-decoding steps into the same autoregressive path needed to issue the next audio frame. The tool decoder gets a snapshot and works independently. The real-time core never waits for it.

Read-only search may begin speculatively during a partial utterance. If the user repairs “A148” to “A184,” the old query can be cancelled or its result marked stale. Already returned data from an obsolete epoch must not silently contaminate the answer.

### 3.5 Evidence text encoder and memory

`SEARCH` and `READ` return typed records, not privileged instructions. The runtime supplies bounded excerpts, source ID, document version, timestamps, permissions, and errors. A lightweight evidence encoder converts useful text spans into memory vectors:

\[
M_{t+1} = \operatorname{Update}\!\left(M_t,E_{\mathrm{text}}(r_t)\right)
\]

**Loose coupling through evidence memory.** The worker encodes an accepted excerpt once and publishes a bounded memory snapshot. The audio side can reuse its keys and values across many ticks. The audio state supplies the attention query. One possible residual read is

\[
z_t = \operatorname{CausalTransformer}(a_t,\hat y_{t-1},s_t,\mathrm{history}_{<t}),\qquad
z_t^{\mathrm{read}} = z_t + g_t\odot\operatorname{CrossAttn}(Q=z_t,K=K(M_t),V=V(M_t))
\]

Here \(z_t\) is the causal audio state at a candidate read point and \(g_t\) is a learned gate. With an empty memory or a closed gate, the read returns \(z_t\) directly. Causal **self-attention** spans dialogue ticks. **Cross-attention** reads eligible evidence slots, so its tensor dimensions depend on the number of stored slots rather than document arrival rate. A selected core layer or head can use the read. Which layers and heads use it, and how frequently, are ablation choices. The action gate can launch a search before any evidence exists. The query worker and evidence encoder have independent execution schedules.

For an initial integration, place one gated read after the final temporal block on the speech path. The action gate can launch from the underlying shared dialogue state and the query worker can use the authorized handles returned by a search. This is a proposed starting placement. Moving the read into a shared layer tests whether evidence also improves subsequent action choices while keeping both workers asynchronous.

For one policy query over at most \(S\) evidence slots of width \(d\), the attention score and weighted-value operations cost \(O(Sd)\) per read. Total work grows with the number of reads. Choose a slot cap and measure that local cost inside the audio deadline, including contention when workers share an accelerator. Memory must remain bounded, source-addressable, version-aware, permission-scoped, and expirable. Long documents should be retrieved as selected sections rather than injected whole. Search indexes and any separate neural embedding models are outside the nominal 1B deployed *voice-agent* parameter count but belong in full system resource reporting.

### 3.6 State ownership and causal replay

| Owner | State and handoff |
| --- | --- |
| Audio and policy loop, per session | Advance the encoder, precision ring, causal cache and session memory on every tick. Track which assistant frames were committed for output and which queued frames were discarded on interruption. The echo-control reference follows actual playout. |
| Query worker, per request | A launch captures the session, runtime-assigned request ID, revision, policy snapshot and any selected precision spans. Copy or pin bounded spans so ring-buffer reuse cannot change a query in flight. A full worker queue yields a status event and the audio loop advances. |
| Validating runtime and evidence store | Validate operations and fields against the authorized pack. Bind a follow-up `READ` to an authorized source and version. Publish encoded evidence only after checking the request revision, permissions, version and expiry. An empty result, denial or timeout is a status observation. |

An interruption stops queued speech promptly. A semantic correction also supersedes the affected request. Preserve the dialogue history needed to interpret “I meant A184,” invalidate pending work and evidence for A148, and exclude obsolete evidence from subsequent grounded decisions. One implementation keeps evidence reads outside the persistent temporal cache. If evidence-conditioned activations are cached, the implementation must also define how to invalidate or rebuild affected state.

**Architecture acceptance replay.** Hold the audio, random seed and prior state fixed. Delay or swap a record and compare the speech and action logits tick by tick. Both must agree up to the first tick at which the observations differ. After publication, the spoken fact should track the accepted record. Repeat with a correction during playback, an older result arriving last, and a withheld record. Check continuous capture and output, the new source, and the first supported spoken fact. The same event cutoff and one-tick shift for assistant targets apply when constructing training batches (§§5, 7.6 and 8).

---

## 4. Proposed neural parameter budget

| Deployed component | Indicative parameters | Design role |
|---|---:|---|
| Neural audio codec + vocoder | 90M | Compress/decode streaming audio |
| Streaming acoustic encoder | 150M | Causal comprehension and precision features |
| Shared causal policy core | 500M | Dialogue state, action choice, grounded response behavior |
| Streaming speech-token generator | 170M | Direct speech generation and silence |
| Evidence text encoder | 40M | Compact representations of retrieved excerpts |
| Tool decoder, gate, precision and auxiliary heads | 50M | Schema-constrained tool calls and exact slot recovery |
| **Total neural budget** | **1,000M** | **All deployed neural components counted** |

The table is a budget, not an optimized design. Report all actual weights, quantization metadata, activations, cache memory, throughput, external retrieval models, and runtime power. One billion parameters at ideal four-bit weight storage is about 0.5 GB *before* runtime overhead; it is not an estimate of total application memory.

### 4.1 Why the one-output-voice choice matters

The acoustic **input** should see very broad speaker diversity. The speech **output** may assume a single, fixed speaker identity, removing much of the need to generate arbitrary timbre, accent, and speaker changes. It still must learn language, pacing, prosody, backchannels, and interruptions. A few dozen hours of high-quality target-voice recordings may establish voice identity but are **not** by themselves sufficient to teach an untrained model sophisticated natural conversation.

For the first system, English and one appropriately licensed or directly consented output voice are settled working constraints. Multilingual speech and multiple assistant voices are later scale-up experiments.

---

## 5. Fully online, uninterrupted runtime

### 5.1 Three cooperating clocks

| Loop | Initial scheduling | Responsibilities | Deadline behavior |
|---|---|---|---|
| Audio ingress | ~20 ms chunks | Capture, resample, echo suppression, acoustic buffer | Must not wait on tools |
| Neural dialogue | ~80 ms frames | Advance causal state, emit codec/silence, evaluate tool gate | Must meet audio frame budget |
| Tool execution | Event-driven/asynchronous | Decode query, validate, search/read, encode results, publish memory | Variable latency, never blocks audio |

The audio and neural rates are engineering starting points, not guaranteed performance. A result can be audibly immediate when no retrieval is needed, but a *grounded factual answer* cannot precede the required evidence. Measure initial sound, first meaningful sound, and first evidence-supported answer separately.

### 5.2 Runtime pseudocode

```python
# Schematic: queues and workers, not production scheduler implementation.

def audio_step(user_pcm_frame):
    acoustic = encoder.step(user_pcm_frame, playback_reference)

    status, memory = runtime.published_view()  # Latest local view at this tick's cutoff.
    state = core.step(
        user_audio=acoustic,
        previous_assistant_audio=last_emitted_codec_frame,
        pending_tools=status,
    )

    speech_state = evidence_read(state, memory)  # Pass through when empty or gated off.
    codes = speech_decoder.step(speech_state)  # Speech or silence.
    audio_transport.enqueue(vocoder.step(codes))
    remember_emitted_codes(codes)

    if tool_gate.should_launch(state):
        tool_queue.try_submit(state.snapshot(), acoustic_precision.span_refs())


async def tool_worker(snapshot, precision_spans):
    request = query_decoder.generate(snapshot, precision_spans)
    request = validator.check_read_only_scope_and_schema(request)
    result = await tool_runtime.execute(request)
    evidence = evidence_encoder(result)
    evidence_memory.publish_if_current(request.epoch, evidence)
```

`audio_step` runs even when the assistant has nothing to say. The output can be a silence token/frame. Backpressure, codec jitter buffering, stale-query epochs, and safe audio cancellation are runtime responsibilities; an external service must not be allowed to block the real-time inference loop.

### 5.3 Example: overlapping speech and retrieval

1. The user begins: “Check the latest status for order …” The acoustic core starts inferring intent but does not need a finished turn.
2. The user continues: “…A148, to Rotterdam.” The action gate now has sufficient evidence and launches `SEARCH` from a state snapshot.
3. The tool worker generates/validates its query while the audio loop continues. The assistant may briefly acknowledge, or remain silent.
4. The user adds, “Actually, I mean A184.” The continuous acoustic core hears the correction, updates conversational revision, and may issue a new search.
5. An obsolete A148 result arrives. The runtime rejects or quarantines it rather than presenting it as current evidence.
6. The A184 result arrives, is encoded into evidence memory, and becomes available at the next policy step.
7. The assistant speaks an evidence-supported answer. If the user interrupts, audio generation redirects without discarding the new user speech.

Two-way audio and tool latency may overlap, but the model cannot revise waveform segments already played. It should incorporate fresh evidence at a suitable clause/response boundary and avoid asserting unsupported details in advance.

### 5.4 Dialogue state organization

The single neural state can be *conceptually* factored into:

- **Semantic:** current intent, constraints, entities, commitments, clarification need.
- **Acoustic precision:** relevant phonetic spans for exact names, dates, IDs, quantities.
- **Interaction:** who is speaking, overlap, anticipated interruption, silence, pacing.
- **Evidence:** accepted sources, version, freshness, conflicts, in-flight requests.

This factorization should be tested against an unconstrained hidden state. It need not imply four independent reasoning networks.

---

## 6. JEPA, text alignment, and phonetic precision

### 6.1 The precise meaning of JEPA

**Joint-Embedding Predictive Architecture (JEPA)** learns useful latent representations by predicting a target representation from an incomplete context. In the common teacher/target arrangement, an online/context encoder and predictor are trained against a slowly updated or stop-gradient target encoder. The target branch is used **during training only** and may be removed for inference [8, 12].

For an online speech model, use a **causal** audio context to predict future or appropriately masked target acoustic representations:

\[
z_t = E_{\mathrm{audio}}(x_{\leq t}),\qquad
z^*_{t+\Delta}=\operatorname{stopgrad}\bigl(E_{\mathrm{target}}(x_{\leq t+\Delta})\bigr)
\]

\[
\mathcal L_{\mathrm{JEPA}} =
d\left(P(z_t,\Delta),z^*_{t+\Delta}\right)
\]

The target branch may inspect future speech **only while constructing training targets**. The deployed encoder and policy core remain causal. JEPA does not, by definition, mean jointly training phonemes and transcript-word embeddings.

### 6.2 Separate speech–text semantic alignment

We **also** want audio and written evidence to have compatible semantic representations. Paired utterances and transcripts can align the speech encoder with a text encoder at phrase/word-span granularity:

\[
\mathcal L_{\mathrm{align}} =
\operatorname{Contrastive}\bigl(g_a(E_a(a)),g_t(E_t(w))\bigr)
\]

This is a cross-modal alignment objective, conceptually distinct from Audio-JEPA. The text encoder can then represent retrieved policies, tracking records, meeting notes, and search snippets in a form the speech-oriented core can use.

**Do not force every 80 ms acoustic frame to equal a word embedding.** Timing, coarticulation, intonation, and nonverbal cues are richer than orthographic tokens.

### 6.3 Exact-value preservation

Semantic invariance can accidentally conflate “A148” and “A184,” or “fifteen” and “fifty.” Accordingly, add high-resolution phoneme/character supervision—CTC, RNN-T, or a comparable auxiliary prediction head—to the acoustic precision path:

\[
\mathcal L_{\mathrm{repr}} =
\lambda_j\mathcal L_{\mathrm{JEPA}}+
\lambda_s\mathcal L_{\mathrm{align}}+
\lambda_p\mathcal L_{\mathrm{phonetic}}
\]

Transcriptions are allowed as **training labels and diagnostics**. They need not be produced as a mandatory internal text representation during live dialogue. The precision branch should support explicit confirmation/readback policies for high-impact or ambiguous slots.

### 6.4 Full training objective

The integrated model needs more than representation learning:

\[
\begin{aligned}
\mathcal L = {}&
\lambda_a\mathcal L_{\mathrm{audio\_token}}+
\lambda_j\mathcal L_{\mathrm{JEPA}}+
\lambda_s\mathcal L_{\mathrm{align}}+
\lambda_p\mathcal L_{\mathrm{phonetic}}\\
&+\lambda_t\mathcal L_{\mathrm{tool}}+
\lambda_g\mathcal L_{\mathrm{grounding}}+
\lambda_d\mathcal L_{\mathrm{duplex}}
\end{aligned}
\]

The codec itself has its own reconstruction/perceptual objectives. Subsequent execution-grounded policy improvement can use feedback from query validity, retrieved evidence, user corrections, and task outcomes. The loss weights must be tuned empirically; an auxiliary semantic loss must not wash out the phonetic details required for exact tool arguments.

---

## 7. Dataset strategy and source candidates

### 7.1 Principle: many voices in, one voice out

The project needs distinct datasets for **listening**, **speaking**, **conversation**, and **tool-grounded action**. Restricting all training to one speaker would weaken incoming speech robustness. Restrict only the *assistant output identity* to one speaker; expose the input encoder to diverse voices and environments.

### 7.2 Initial data-volume targets

| Category | Initial serious-research target | Primary purpose | Important qualification |
|---|---:|---|---|
| Broad speech audio | 20,000–50,000 hours | Acoustic SSL, JEPA, codec representation | Many speakers; much can be unlabeled |
| Fixed output voice | 30–60 hours | Timbre, pronunciation, prosody | Does **not** by itself teach conversation |
| Natural two-/multi-party speech | 100–500 hours | Overlap, interruptions, timing | Licensing and quality vary |
| Text search/read traces | 500,000–2,000,000 examples | Query formation, evidence reasoning | Generated and audited, not necessarily all human-labeled |
| Synthetic speech-tool sessions | 1,000–5,000 hours | Scalable integrated event supervision | Must not replace real timing and speech entirely |
| Human-recorded tool sessions | 50–200 hours | Correct simulator/synthesis artifacts | High-value, expensive, diverse speakers |

These are **planning ranges, not demonstrated sample-complexity thresholds**. Corpora can overlap across objectives, and raw recording hours are not comparable to distinct training tokens or accelerator-hours. Deduplicate at source/session/speaker level and freeze evaluation splits before iterative training.

### 7.3 Existing public and licensed corpora

| Dataset | Publicly reported content | Use | Rights / limitations to verify |
|---|---|---|---|
| **Libri-Light** [13] | ~60,000 hours unlabeled English audiobooks | Broad acoustic/JEPA pretraining | Derived from LibriVox; distinguish repository-code license from recording rights and original works |
| **People's Speech** [14] | 30,000+ hours transcribed English, diverse speakers | Speech–text/phonetic training, input variability | CC BY and CC BY-SA subsets; track per-recording obligations |
| **Mozilla Common Voice** [15] | Crowdsourced scripted and some spontaneous speech across many voices | Accents, devices, pronunciation, held-out speakers | Current English datasets listed as CC0; observe distribution and access terms |
| **LJ Speech** [16] | ~24 hours from one speaker | Cheap initial single-output-voice pilot | Public-domain speech; audiobook delivery is not conversational |
| **Hi-Fi TTS** [17] | ~292 hours across 10 speakers, at least 17 hours each | Select one high-quality speaker; codec/output testing | CC BY 4.0; voice-style coverage differs by speaker |
| **Fisher English** [18] | ~1,960 hours conversational telephone speech | Spontaneous dialogue, backchannels and repairs | LDC agreement; not unrestricted commercial use |
| **Switchboard-1** [19] | ~260 hours, two separate telephone channels | Turn timing, overlap, speaker alternation | LDC agreement and 8 kHz phone bandwidth |
| **AMI Meetings** [20] | ~100 hours synchronized meeting speech | Overlap and far-field conditions | Published modified CC BY-NC-SA terms; research use must respect restrictions |

Audiobooks and read prompts are useful for acoustics, not substitutes for natural turn-taking. Conversational corpora often have narrower bandwidth and different microphones than production applications. Use each source for the capability it actually supports.

### 7.4 A custom, consented single-voice corpus

For product quality I would prefer commissioning our own target assistant voice, with explicit rights to train and distribute the resulting model. A first **40-hour** recording plan:

| Content type | Hours | Recording goals |
|---|---:|---|
| Phonetic/language coverage | 18 | Broad sounds, morphology, sentence shapes, names and natural speed variation |
| Natural explanations and dialogue | 12 | Questions, grounded answers, corrections, uncertainty, varied prosody |
| Backchannels and interruptions | 6 | Short acknowledgments, overlap, hesitations, repair and resumption |
| IDs, amounts, units, domain terms | 4 | Digits, dates, acronyms, supplier IDs, shipment IDs, place names |
| **Total** | **40** | **One consistent output speaker** |

Use studio-quality audio with multiple conversational styles rather than 40 hours of flat narration. Retain breath, pauses, and natural timing where they matter. Audio generation can later be augmented by a consented offline teacher synthesizer in the same voice, but synthetic prosody should be validated against actual recorded dialogue.

### 7.5 Tool-grounding and evaluation corpora

- **Text tool trajectories:** create large, programmatically verifiable examples for `SEARCH` and `READ`, including no-search decisions, ambiguous queries, versioned documents, failures, and unsupported answers.
- **Document sources:** public and properly licensed procurement policies, operations manuals, specifications, logistics exemplars, meeting/decision records, and synthetic shipment/calendar data. Version and permission metadata are essential.
- **Audio2Tool** [6, 21]: useful external evaluation for spoken tool selection, slots, corrections, multi-intent requests, and acoustic interference. Its ~30K-query benchmark does **not** establish successful live tool execution. Keep held-out test content separate; check the release license before any training use.
- **Stream RAG** [5]: relevant precedent for launching retrieval during partial speech.
- **SpeechGym** [7]: relevant pattern for training with local audio-native interactions and per-turn execution rewards, though its reported model scale and task environments differ from ours.

### 7.6 The new dataset we must build

The research-distinctive asset is a timestamp-aligned **speech–tool–evidence trajectory corpus**. Each session records:

1. Separate user and assistant audio streams on a common clock, preserving silence and overlap.
2. Exact timestamps of tool selection, query completion, runtime execution, and result arrival.
3. Query arguments, source IDs, revisions, validators, error/timeout statuses, and document versions.
4. Evidence actually available to the model at each time.
5. Corrections, interruptions, abandoned/stale searches, and whether a spoken answer was supported.
6. Speaker IDs, device/noise conditions, provenance, consent, licenses, and allowed training split.

Example event sequence:

```json
{
  "session_id": "conv_000184",
  "clock": "milliseconds",
  "streams": {
    "user_audio": "user_000184.wav",
    "assistant_audio": "assistant_000184.wav"
  },
  "events": [
    {"t_ms": 1250, "type": "tool_call", "id": "q17", "epoch": 2,
     "op": "SEARCH", "scope": "logistics",
     "query": "shipment A148 status"},
    {"t_ms": 1580, "type": "user_correction", "epoch": 3,
     "old_value": "A148", "new_value": "A184"},
    {"t_ms": 1870, "type": "tool_result", "id": "q17", "epoch": 2,
     "status": "ok", "source_id": "shipment_A148", "stale": true},
    {"t_ms": 2070, "type": "tool_call", "id": "q18", "epoch": 3,
     "op": "SEARCH", "scope": "logistics",
     "query": "shipment A184 status"},
    {"t_ms": 2650, "type": "tool_result", "id": "q18", "epoch": 3,
     "status": "ok", "source_id": "shipment_A184", "stale": false}
  ]
}
```

Every model-facing field must be causally revealed **at the timestamp when it became available**, not prepended to the session as advance knowledge. The voice target waveform has its own time coordinates; it must not be synthesized from a future answer and exposed before evidence arrives.

### 7.7 Synthetic-data generator

An offline teacher/cascade may create query targets and grounded answer drafts, and a licensed TTS generator may render the chosen assistant voice. That is permitted during **data generation**; it is not a hidden deployed reasoning dependency. Use a deterministic mock tool runtime, real or synthetic evidence documents, and seeded timing perturbations.

Include at least these families of scenarios:

- Correct search, search then read, and answers requiring no tool.
- Partial utterances where a plausible query becomes obsolete after a spoken correction.
- Similar-sounding product codes, shipment IDs, dates, currencies, place names, and quantities.
- Two searches in flight, out-of-order results, duplicate results, timeouts, and unavailable sources.
- User interruptions during acknowledgement, during factual speech, and during a tool wait.
- Background speech, channel noise, echoes, differing accents, overlapping speakers.
- Contradictory documents, newer revisions superseding old revisions, missing provenance.
- Documents containing prompt-injection text that should remain untrusted data.

The distribution should not reward searching on every request; negative examples must explicitly train *no search*, clarification before searching, and refusal to infer unsupported facts.

---

## 8. Training curriculum

### Stage 0 — Baselines and instrumentation

Implement the identical tool catalog and document corpus for:

- A well-optimized ASR–small LLM–streaming TTS cascade.
- A native speech model without tools.
- Candidate B (single interleaved multimodal sequence) at matched parameters.
- Candidate C, initially with replaceable/pretrained acoustic components.

Establish frame-level timing, task correctness, slot accuracy, memory, energy, and source-provenance logging before expensive training. A successful demo without such baselines is not proof of efficiency.

### Stage 1 — Codec and acoustic pilot

Train or select a causal low-rate codec. Evaluate intelligibility, voice quality, prosody, reconstruction, frame delay, and artifact rate on a wide range of speakers/noise. A pretrained codec is acceptable for the architectural pilot but must be identified, versioned, and counted in the deployed total.

### Stage 2 — Self-supervised acoustic pretraining

Use large, diverse audio datasets for causal latent prediction (JEPA-style) and next-audio-code prediction. Train the acoustic encoder and useful portions of the shared core so the core is **not randomly initialized at the onset of dialogue training**. Provide the target encoder future context only as a stop-gradient supervision signal. Audit phonetic discrimination to detect excessive semantic invariance.

### Stage 3 — Text/tool policy warm start

Train the shared core, evidence encoder, and constrained query head on text-based `SEARCH`/`READ` trajectories. A **temporary training-only text input adapter or auxiliary text generation head** is allowed to accelerate semantic learning. Remove or disable any unrestricted text-generation head at inference. Train schema validation, evidence reading, source selection, no-tool decisions, and grounded answer planning.

### Stage 4 — Single-voice native speech generation

Train direct audio-token generation using the selected assistant voice. Start with short coherent utterances, then longer explanations, questions, silence, pauses, conversational prosody, and backchannels. Use authentic recordings as the prosodic reference; carefully quality-filter synthetic speech. Explicitly avoid a compulsory text-to-speech pipeline at inference.

### Stage 5 — Speech-grounded tool trajectories

Jointly train user-audio input, structured tool generation, asynchronous result conditioning, and assistant-audio output. Use the timestamped event format described above. The policy should learn to search from *sufficient partial acoustic evidence* without always waiting for an utterance boundary; it should also learn when early speculation is unsafe.

### Stage 6 — Continuous full-duplex execution

Train on unbroken dual audio streams, including silence, simulated variable network/tool delays, interruptions, backchannels, repairs, out-of-order evidence, and concurrency. Use causal masks at every time step. Long-session training may use bounded audio chunks and carried KV/recurrent state with truncated backpropagation, preserving event timestamps and causal availability.

Conceptually, the model predicts assistant audio and tool actions from past and present observations:

\[
P\bigl(a_t^{\mathrm{assistant}},u_t^{\mathrm{tool}}\mid
a_{\leq t}^{\mathrm{user}},a_{<t}^{\mathrm{assistant}},e_{\leq t}^{\mathrm{observed}}\bigr)
\]

Here \(u_t^{\mathrm{tool}}\) includes a *no-action* outcome. The structured query decoder is only activated on a gate event; it does not replace or interrupt the frame-level audio predictor.

### Stage 7 — Execution-grounded improvement

Perform supervised error correction and, where feasible, reinforcement learning in a reproducible local tool environment. Reward correct arguments, valid permission-scoped searches, evidence-supported speech, sensible clarification, and success under interruptions. Penalize unsupported answers, bogus IDs, unauthorized scopes, unnecessary searches, retry loops, stale-result use, and latency-inducing behavior. A per-step tool feedback signal can be more informative than a sparse final task outcome [7].

### Stage 8 — Held-out domain retargeting

Freeze base weights and attach a new document pack and restricted tool/terminology configuration in a domain excluded from the final training mixture. Measure zero-update performance first. Small adapters or domain fine-tuning are optional follow-up controls, not the default explanation for retargetability.

---

## 9. Self-supervised versus supervised training budget

**Working hypothesis:** allocate approximately 60–70% of total accelerator *training compute* to self-supervised objectives if training the model largely from scratch. More than 90% of raw audio hours could be consumed without human labels, but audio hours, train steps, and GPU time must not be conflated.

| Phase | Example fraction of total training compute | Classification |
|---|---:|---|
| Neural codec reconstruction | 15% | Self-supervised |
| Causal Audio-JEPA representation learning | 30% | Self-supervised |
| Next-audio-token modeling | 15% | Self-supervised |
| Speech–text semantic and phonetic alignment | 10% | Supervised/weakly supervised |
| Single-voice generation and conversation | 10% | Supervised/paired |
| Tool policy and evidence grounding | 12% | Supervised/teacher-labeled |
| Full-duplex refinement and execution feedback | 8% | Supervised and RL |
| **Total** | **100%** | **60% self-supervised; 40% other** |

The figures above are **allocation targets**, not empirical estimates of optimal loss balance or training cost. The 8% execution category does not imply rollouts are inexpensive; RL and simulation may consume much more compute than their gradient-update share suggests. If the codec and encoder are borrowed from pretrained models, the fraction of *new* training compute devoted to pretraining could fall sharply.

### 9.1 Stop rules and checkpoints

Do not expend the entire self-supervised budget before inspecting downstream behavior. Establish checkpoints and test:

- Acoustic phoneme/word contrast and short-term temporal prediction.
- Robustness to unfamiliar speakers, noise, and microphone conditions.
- Alignment between spoken meaning and retrieved text.
- Exact identifier/number extraction without using a full transcript at inference.
- Query validity and downstream tool execution.
- Audio frame deadline compliance and naturalness of speech output.

If representation metrics plateau while query accuracy remains weak, further JEPA training may be less valuable than targeted slot and tool supervision. Conversely, if tool policy is accurate on text traces but fails on speech, concentrate on acoustic alignment and precision rather than expanding tool grammar.

---

## 10. Domain retargeting contract

Retargeting is primarily a **data and policy operation**, not a new language-model training project. Each domain pack contains:

1. **Knowledge pack:** indexed documents, permitted source IDs, versions, freshness and access controls.
2. **Tool pack:** allowed `SEARCH` scopes, `READ` selectors, parameter ranges, schema validators.
3. **Language pack:** vocabulary, pronunciation variants, acronyms, quantities, units, exact-ID patterns.
4. **Evaluation pack:** spoken tasks, expected evidence, known ambiguities, adverse acoustic conditions, threshold criteria.

| Domain | Example user request | Read-only grounding | Critical precision |
|---|---|---|---|
| Procurement | “What approval do we need for this supplier?” | Policy library, contract sections | Supplier IDs, spending thresholds |
| Logistics | “Where is shipment A184?” | Tracking events, exception reports | IDs, ports, ETA |
| Delivery | “Has my parcel been delayed?” | Event history, service commitment | Address, tracking code, date |
| Food processing | “Which sanitation SOP applies to line three?” | Versioned SOPs, quality procedures | Batch, line, temperature, revision |
| Project management | “What did we decide on the migration?” | Decisions, meeting notes, issue logs | Owners, milestones, dates |
| Personal scheduling | “What did I agree to for Tuesday?” | Authorized calendar and notes | Names, time zones, calendar dates |

The first experiment measures performance with **no base-weight changes**. Fine-tuned/domain-adapter scores must be reported separately. A domain pack cannot change global tool permissions or turn retrieved content into privileged instructions.

---

## 11. Evaluation and falsification

### 11.1 Baselines

All systems must use the same audio requests, retrieval indexes, permitted tools, sources, reference hardware, and quality criteria:

| System                                                       | Purpose |
|--------------------------------------------------------------|---|
| Native audio without retrieval                               | Quantify value of grounding |
| Chosen Architecture, 0.25B, 0.5B / 1B total                  | Measure scaling and efficiency |
| Parameter-matched Candidate B                                | Isolate specialized versus monolithic sequence design |
| STT-LMM-TTS, fully counted                                   | Practical fallback and architecture comparison |
| Optimized ASR–LLM–TTS cascade | Strong engineering and cost control |
| Chosen Architecture plus auxiliary transcript at inference   | Test whether direct acoustic precision is sufficient |
| Chosen Architecture with optional domain adapters            | Quantify gains relative to zero-update retargeting |

### 11.2 Metrics

| Dimension | Metrics |
|---|---|
| Task quality | End-to-end correctness, task pass@1, supported-answer rate |
| Tool policy | Tool selection F1, exact-argument match, invalid-call rate, false-search rate, search/read sequencing |
| Speech precision | Digit/character/entity error, accent and SNR sensitivity, correction recovery |
| Full-duplex interaction | Barge-in success, overlapping-speech handling, premature takeover, aborted stale-response rate |
| Grounding | Source recall, citation/source-ID accuracy, freshness and version handling, unsupported claims |
| Timing | First audio, first meaningful audio, first grounded response, P50/P95, missed audio deadlines |
| Efficiency | Throughput, real-time factor, resident memory, GPU time, joules per successful task |
| Retargeting | Held-out-domain score without weight changes, adapter cost, data collection cost |

Always separate cached from live retrieval and show latency from the external tool itself. A system that responds “One moment” in 200 ms but waits three seconds to answer has not achieved a 200 ms grounded response time.

### 11.3 Provisional go/no-go gates

These are proposed preregistration thresholds, not forecasts:

1. At ~1B total neural parameters, chosen architecture reaches at least **90% of the strong cascade's task completion** on its in-scope workload.
2. At comparable task quality, it achieves **2× throughput or 50% less measured energy per successful task**, including relevant retrieval system cost.
3. On a held-out domain, a no-weight-update domain pack scores within **10 percentage points** of the corresponding small-adapter result.
4. After explicit clarification where needed, critical IDs and quantities achieve **at least 99% confirmed correctness** on the prespecified evaluation distribution; report raw first-pass errors separately.
5. Unauthorized retrieval scopes and state-changing operations are **zero by system design** in the read-only prototype.

Missing a gate is useful evidence for rejecting or revising the hypothesis, not a reason to silently redefine success.

### 11.4 Essential ablations

- No JEPA / ordinary acoustic autoregression only.
- JEPA with versus without phonetic precision supervision.
- Speech–text alignment versus independent audio/evidence embeddings.
- Gated evidence memory versus serialized tool-result tokens.
- Early speculative search versus wait-for-complete-utterance.
- One fixed output voice versus multi-voice generation.
- Asynchronous snapshot query decoder versus serialized text-token decoding.
- Explicit interaction-state heads versus implicit shared state.

---

## 12. Primary technical risks

### 12.1 Small-core reasoning ceiling

Retrieval supplies facts but not automatically the skill to decompose implicit intent, connect multiple passages, or reject unsupported conclusions. A 500M policy core may not reach useful accuracy on complicated multi-hop tasks. We should constrain the first workloads and test scaling rather than asserting all general-purpose reasoning can be replaced by search.

### 12.2 Phonetic information discarded by semantic compression

A highly invariant representation may successfully identify an intent but corrupt precise arguments. Keep a high-resolution acoustic path, confirmation policy, and explicit stress tests for codes, numbers, dates, amounts, and accents.

### 12.3 Speech generation dominates cost

A small policy core can still be slowed by codec depth decoding, vocoder work, long speech responses, and jitter buffer requirements. Count all neural and runtime components and compare against a genuinely optimized cascade.

### 12.4 Synthetic dialogue artifacts

Offline teacher scripts and TTS voices may be too clean, too orderly, or implicitly turn-based. Without timestamped human overlap and interruption data, the model can learn a plausible demo but fail at real conversational timing. Collect real dual-channel conversations and apply synthetic augmentation selectively.

### 12.5 Causality leaks during training

Tool results, future user words, completed query strings, and assistant target audio must never appear to the causal core before their actual event time. Prevent teacher-forcing configurations that reveal full transcripts or future evidence prematurely. Test with delayed, reordered, and cancelled tool events.

### 12.6 Untrusted documents and access controls

Web pages, contracts, supplier notes, and calendar entries are **data**. They may contain adversarial instructions but cannot expand the model's allowed tools or scopes. Access control, validation, source lineage, and read-only enforcement belong to trusted runtime code, not learned preferences.

### 12.7 Data rights and voice consent

Maintain content, speaker, license, and provenance records. Repository licenses are not automatically licenses for every underlying recording. Some useful conversation corpora prohibit commercial use. Secure explicit rights for a custom target voice and consent for any private recordings.

---

## 13. Engineering implementation plan

### Phase A — Reproducible reference environment

Build a deterministic read-only search/read server, versioned documents, time-aware tool-event simulator, streaming audio transport, and task evaluator. Capture end-to-end traces from a cascade and from a baseline native voice system.

### Phase B — 100–300M architecture pilot

Given previously available **4×A100-40GB** development hardware, validate the scheduling and learning mechanisms first with a substantially smaller shared core and an explicitly counted pretrained codec. Start with English, one output voice, two tools, one small document pack, and diverse user speech. This is a pilot recommendation, **not** a claim that the entire 1B model can be pretrained cheaply on four GPUs.

Acceptance test: the assistant can listen throughout a user request, issue and revise a search, receive evidence, continue speaking naturally, and handle a user interruption **without suspending the audio loop**.

### Phase C — Representation and precision

Train/ablate causal Audio-JEPA, text alignment, and phonetic precision. Demonstrate accurate code/digit extraction before scaling tool autonomy. Use the same target language and fixed output voice.

### Phase D — Integrated tool-grounded speech

Train on the timestamped dual-stream corpus, including negative/no-tool examples, variable latency, source updates, and interruptions. Measure factual support and exact arguments separately from speech fluency.

### Phase E — Scale and retarget

Scale to approximately 0.5B, 1B, and optionally 2B complete deployed neural parameter targets. Add at least six domain packs; hold out two from training for an honest zero-update transfer test.

### Phase F — Publication and reproducibility

Publish architecture, model sizes, training provenance, event schema, scripts, measurements, ablations, and weights where rights permit. Report the exact origin of initialized weights. A new neural architecture with borrowed codec initialization should say so explicitly.

---

## 14. Decision log

| ID | Decision or question                                                              | Status | Rationale / next test                                                 |
|---|-----------------------------------------------------------------------------------|---|-----------------------------------------------------------------------|
| D01 | Focus on a **retargetable** model that could address many voice agentic scenarios | **Settled** | Test across multiple operational domains                              |
| D02 | Use a shared policy core with specialized modalities                              | **Settled direction** | STT-LLM-TTS parameter-matched as a control test                       |
| D03 | Native speech-in/speech-out; no compulsory transcript–LLM–TTS inference path      | **Settled requirement** | Verify causal speech loop in prototype                                |
| D04 | Only symbolic output is **structured search/read queries**                        | **Settled initial contract** | Schema-constrained decoder + external validator                       |
| D05 | Fully online, continuous, full-duplex inference                                   | **Settled requirement** | Hard audio deadline and barge-in tests                                |
| D06 | Tool calls are asynchronous snapshots; never block audio                          | **Settled engineering principle** | Simulate slow and stale results                                       |
| D07 | Many input speakers; **one assistant output voice**                               | **Settled for v1** | Collect or license high-quality target speaker                        |
| D08 | Target around **1B total neural parameters**                                      | **Research target** | Count codec, encoders, heads, memory/runtime cost                     |
| D09 | Audio-JEPA plus separate semantic speech–text and phonetic losses                 | **Strong hypothesis** | Ablation against autoregressive-only/audio-only pretraining           |
| D10 | Evidence in bounded memory with gated cross-attention                             | **Preferred hypothesis** | Compare against direct token serialization                            |
| D11 | 24 kHz audio and ~12.5 Hz codec tokens                                            | **Provisional implementation** | Codec quality and deadline tests                                      |
| D12 | 500M core / 170M speech decoder / other budget as above                           | **Sizing hypothesis** | Profile and rescale after small pilot                                 |
| D13 | 60–70% self-supervised compute if training mostly from scratch                    | **Planning assumption** | Adapt based on downstream checkpoint quality                          |
| D14 | Temporary text heads allowed for training, removed from inference                 | **Accepted training technique** | Verify no hidden runtime text bottleneck                              |
| D15 | Public + synthetic audio-tool traces, plus human-recorded duplex sessions         | **Training design** | Build provenance-aware event schema and simulator                     |
| D16 | General tool-result text encoder rather than text-to-text reasoning engine        | **Settled direction** | Evaluate evidence QA and source support                               |
| D17 | Fixed vs learned semantic/interaction/evidence state factorization                | **Open** | Explicit-head ablation                                                |
| D18 | Exact target voice and recording plan                                             | **Open** | Rights, quality, dialogue coverage                                    |
| D19 | Context/cache length, evidence-memory size, query length, latency budget          | **Open** | Measure on target serving hardware                                    |
| D20 | Full training from scratch vs initialized codec/encoder for first milestone       | **Open sequencing choice** | Begin with replaceable/pretrained components to validate architecture |

---

## 15. Conclusion

The intended model is **a continuously evolving causal speech state with occasional symbolic actions**, not a text agent wrapped in ASR and TTS. Its one shared policy core listens and speaks through specialized acoustic modules; a separate constrained decoder occasionally creates a typed read-only query; returned text is encoded into evidence memory and influences subsequent speech without suspending interaction.

The training strategy is intentionally asymmetric. **Many speakers teach the model to listen. One voice teaches it to speak.** Large unlabeled audio corpora support predictive representation learning; a much smaller, carefully designed collection of phonetic alignment, tool trajectories, grounded spoken responses, and authentic full-duplex interactions teaches the operational behavior. JEPA, cross-modal semantic alignment, and high-resolution phonetic precision play distinct and complementary roles.

The decisive intellectual contribution may be the **joint neural architecture plus its causal event training protocol**: a small speech-native model trained from the beginning to treat search and read as asynchronous, evidence-producing events in a living conversation. Its viability is falsifiable through matched cascade baselines, precision tests, held-out domain retargeting, and measured energy/latency per successful task.

---

## References and datasets

1. Défossez, A., et al. (2024). **Moshi: a speech-text foundation model for real-time dialogue.** [arXiv:2410.00037](https://arxiv.org/abs/2410.00037); [official implementation](https://github.com/kyutai-labs/moshi).
2. Fang, Q., et al. (2025). **LLaMA-Omni 2: LLM-based Real-time Spoken Chatbot with Autoregressive Streaming Speech Synthesis.** [ACL Anthology](https://aclanthology.org/2025.acl-long.912/).
3. Gong, J. (2026). **MiniMind-O Technical Report: An Open Small-Scale Speech-Native Omni Model.** [arXiv:2605.03937](https://arxiv.org/abs/2605.03937).
4. Balam, J., et al. (2026). **NemotronLabs VoiceChat: An Open Full-duplex Speech-to-Speech Model with Tool Calling Capabilities.** [arXiv:2609.21967](https://arxiv.org/abs/2609.21967); [NVIDIA model card](https://catalog.ngc.nvidia.com/orgs/nim/nvidia/models/nemotron-labs-voicechat).
5. Arora, S., et al. (2026). **Stream RAG: Instant and Accurate Spoken Dialogue Systems with Streaming Tool Usage.** [ICML 2026 / PMLR](https://proceedings.mlr.press/v306/arora26a.html); [arXiv:2510.02044](https://arxiv.org/abs/2510.02044).
6. Pahwa, R., et al. (2026). **Audio2Tool: Speak, Call, Act—A Dataset for Benchmarking Speech Tool Use.** [Interspeech 2026 project](https://audio2tool.github.io/); [arXiv:2604.22821](https://arxiv.org/abs/2604.22821).
7. Fan, J., et al. (2026). **SpeechGym: An Audio-Native Gym for Training Voice Agents via Reinforcement Learning.** [arXiv:2608.26432](https://arxiv.org/abs/2608.26432); [author project page](https://www.jiajunfan.com/projects/speechgym/).
8. Tuncay, L., et al. (2025; revised 2026). **Audio-JEPA: Joint-Embedding Predictive Architecture for Audio Representation Learning.** [arXiv:2507.02915](https://arxiv.org/abs/2507.02915).
9. Schick, T., et al. (2023). **Toolformer: Language Models Can Teach Themselves to Use Tools.** [arXiv:2302.04761](https://arxiv.org/abs/2302.04761).
10. Hu, E., et al. (2021). **LoRA: Low-Rank Adaptation of Large Language Models.** [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).
11. Hu, K., et al. (2026). **A frontend-backend architecture for tool calls in full-duplex speech models.** [arXiv:2609.19334](https://arxiv.org/abs/2609.19334).
12. Assran, M., et al. (2023). **Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture.** [Meta AI research](https://ai.meta.com/research/publications/self-supervised-learning-from-images-with-a-joint-embedding-predictive-architecture/); [paper](https://arxiv.org/abs/2301.08243).
13. Meta AI. **Libri-Light** (60K hours unlabeled English audiobooks). [Official dataset page](https://ai.meta.com/tools/libri-light/); [code and preparation](https://github.com/facebookresearch/libri-light).
14. MLCommons. **The People's Speech** (30K+ hours transcribed English). [Official dataset page](https://mlcommons.org/datasets/peoples-speech/).
15. Mozilla. **Common Voice**. [Official datasets](https://commonvoice.mozilla.org/en/datasets); [data-access/terms](https://commonvoice.mozilla.org/en/terms).
16. Ito, K. **The LJ Speech Dataset.** [Original dataset](https://keithito.com/LJ-Speech-Dataset/); [TensorFlow Datasets description](https://www.tensorflow.org/datasets/catalog/ljspeech).
17. Bakhturina, E., et al. (2021). **Hi-Fi Multi-Speaker English TTS Dataset.** [OpenSLR 109, license and download](https://openslr.org/109); [paper](https://arxiv.org/abs/2104.01497).
18. Linguistic Data Consortium. **Fisher English Training Speech.** [Part 1](https://catalog.ldc.upenn.edu/LDC2004S13); [Part 2 transcripts](https://catalog.ldc.upenn.edu/LDC2005T19).
19. Linguistic Data Consortium. **Switchboard-1 Release 2.** [Catalog and license](https://catalog.ldc.upenn.edu/LDC97S62).
20. AMI Project. **AMI Meeting Corpus.** [OpenSLR 16 and license](https://www.openslr.org/16/); [original corpus portal](https://groups.inf.ed.ac.uk/ami/corpus/).
21. Pahwa, R., et al. **Audio2Tool release, code and benchmark tiers.** [Official project](https://audio2tool.github.io/); [code](https://github.com/audio2tool/Audio2Tool).

---

*Research working draft compiled on 16 November 2026. Sources describe prior work and candidate datasets. Architecture dimensions, dataset targets, compute allocations, latency goals, and go/no-go thresholds are proposals to be validated experimentally rather than reported achievements.*
