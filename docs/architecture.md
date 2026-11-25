# Fluffy 0.3 evidence architecture

The B3 experiment changes the encoder for a completed READ, including passages explicitly pinned for later use. It keeps the 80 ms causal audio schedule and gated speech cross-attention. Each retrieved passage undergoes full self-attention in its own text sequence. The audio query subsequently attends across all eligible published passage rows. [PassageEncoder](../src/evidence.py) · [Publisher](../src/text.py) · [Policy.branches](../src/model.py)

The trained B4 laptop experiment exercises this interface with the B2/B3 listener and single-voice speaker. A learned turn router, byte query decoder and title/preview pointer drive a real handbook lookup. The B4 pointer selects from the latest table, with one allowed section and one bounded excerpt. The complete 0.3 preset below also defines cross-table and section heads for future training. [Live architecture and measured results](../experiments/phase_b/b4_retrieval/README.md)

## Context capacity and layer count

| Limit | Fluffy 0.3 |
| --- | --- |
| BERT input per passage | 512 WordPiece positions total, including metadata, labels and special tokens. |
| READ body per passage | All three shipped presets take up to **96 UTF-8 bytes**. A custom preset can set `excerpt_bytes` up to **320**. Source and title each have a separate 64-byte allowance and section has 32 bytes. |
| Working speech memory | Up to **two** separately encoded READ excerpts, or 192 body bytes at the default. On each tick a single audio query can score all their published body rows. Up to two explicitly pinned excerpts use a separate standing bank alongside role context. |
| Text self-attention | **Two** full-context BERT encoder blocks per passage, each with two 64-dimensional heads, hidden width 128 and a 128 → 512 → 128 feed-forward network. Both run on the background publication path. |

For example, “The office opens at nine, except on Fridays when it opens at eleven.” occupies 68 UTF-8 bytes. With source `handbook`, title `Handbook` and section `hours`, the pinned tokenizer produces **31 input positions**, of which **15 are body tokens**. The pilot publishes one `[15, 128]` key matrix and one `[15, 128]` value matrix for that passage. A qualification beyond the excerpt boundary is unavailable to the encoder. [Input builder and projection](../src/evidence.py) · [Pilot dimensions](../src/presets/pilot.json)

## Speech and tool outputs from the same audio tick

Every 80 ms the final causal audio state drives two decisions. The speech branch emits a voice decision and audio codes. The action branch emits three operation logits from a learned linear head. The runtime masks illegal choices and dispatches the selected operation with a snapshot of the action state and visible directory. Speech can continue while the worker decodes arguments, executes the command and waits for publication. [Policy branches](../src/model.py) · [Tick, worker and publisher](../src/stream.py)

```mermaid
flowchart TD
    H["Final causal audio state h at tick t"] --> S["Speech branch · standing context + working evidence read"]
    S --> O["Speak or stay silent · audio codes"]
    H --> A["Action branch · role + pending arguments + directory cross-attention"]
    A --> G["Masked operation head · NONE / SEARCH / READ"]
    G -->|NONE| N["No worker launched"]
    G -->|SEARCH| Q["Worker · constrained GRU generates UTF-8 query + EOS"]
    Q --> X["Validate and execute SEARCH against scoped document pack"]
    X --> D["Publish directory · byte-GRU encodes titles, previews and section labels"]
    D -. table summaries on later ticks .-> A
    G -->|READ| P["Worker · select search slot, document slot and section"]
    D -. candidate and section keys at launch .-> P
    P --> R["Validate address, source version and section · execute READ"]
    R --> B["Accepted excerpt → two BERT layers → publish token-level K/V"]
    B -. available on later ticks .-> S
```

| Operation | What the model chooses | What the runtime supplies |
| --- | --- | --- |
| `SEARCH` | A query of up to 256 UTF-8 bytes, terminated by EOS. | Pack scope, empty filters and a four-hit limit for model-generated queries. The directory supports eight search slots with up to 32 candidates per slot. |
| `READ` | Three masked pointers choose a search slot, a document in that search, then an authorized section of that document. | The worker packs the first two choices into `(search_slot << 5) \| doc_slot`, sends the section separately and sets `window=1`. The runtime resolves the byte against the captured table and checks source eligibility again on completion. |

For example, after a search for “office hours,” the directory might place the handbook in search slot 2, document slot 1. On a later tick the model can select that candidate and its `hours` section, yielding `READ(address=65, section="hours", window=1)`. Search previews directly condition action selection. The published passage directly conditions speech. An empty directory masks READ, two occupied worker slots mask both tool operations, and a superseded completion is discarded. [Query decoder](../src/query.py) · [READ pointers](../src/model.py) · [Address resolution and completion](../src/context.py)

## How the text and audio layers connect

The diagram uses the 12-layer audio pilot. `L` counts all BERT input positions for one passage, `N` counts its body tokens, and `M` sums those body tokens across eligible working passages. Shapes omit the single-session batch dimension.

```mermaid
flowchart TD
    subgraph textpath["Background worker · once per changed READ"]
        T["Body + typed metadata → L WordPieces"] --> E["Word + position + segment embeddings [L, 128]"]
        E --> B1["BERT block 1 · bidirectional self-attention + feed-forward"]
        B1 --> B2["BERT block 2 · bidirectional self-attention + feed-forward"]
        B2 --> P["Select body rows [N, 128] → linear 128 to 256 → split K and V"]
        P --> KV["Publish working K and V · each [M, 128]"]
    end
    subgraph audiopath["Speech policy · once per 80 ms tick"]
        A["Current user codes + previous assistant codes"] --> D["Audio input projection + dialogue GRU contribution + tool status"]
        D --> H["12 causal Transformer blocks + final norm → h [1, 768]"]
        H --> Q["Evidence query projection → Q [1, 128]"]
        Q --> X["Score all M keys → softmax → weighted sum of values [1, 128]"]
        X --> G["Project 128 to 768 and apply gate from h"]
        H --> G
        H --> S["h + optional gated standing read from role and pins"]
        S --> ADD["Add working evidence contribution → speech state [1, 768]"]
        G --> ADD
        ADD --> V["Voice head → speak or stay silent"]
        ADD --> C["Depth GRU + eight codebook heads → assistant audio codes"]
        V --> O["Output frame · frozen Mimi decodes voiced codes"]
        C --> O
    end
    KV --> X
```

The speech branch performs one single-head cross-attention read over the working bank after the final audio layer when evidence is available. Standing context uses a separate gated read from the same audio state. The larger audio presets use 24 or 28 causal blocks and keep the same two BERT layers. [CrossRead](../src/text.py) · [Audio core, branches and speech heads](../src/model.py)

## Runtime boundaries

| Boundary | Representation and owner |
| --- | --- |
| Validated READ | The runtime resolves the selected search slot, document, source version and section. It supplies a bounded UTF-8 excerpt and truncation flag. The pilot retains up to two working excerpts of 96 bytes each. |
| Typed encoder input | BERT WordPiece tokenization constructs `[CLS] source: … [SEP] title: … [SEP] section: … [SEP] evidence: <body> [SEP]`. A retained record uses the label `pinned`. A clipped excerpt adds `truncated`. Segment 0 identifies the prefix, segment 1 contains the body and final separator. Scope, version and lifetime remain authoritative runtime metadata. |
| Bidirectional encoder | Google's pretrained BERT-Tiny has two layers, width 128, two heads and learned absolute positions. Within each encoder layer, every body token sees both sides of the passage and its metadata. No audio or other passage enters this self-attention. |
| Evidence bank | Take the final hidden state of **every body WordPiece**. An owned linear projection produces one key and one value per position. With embedding width 128 and N body tokens, the two matrices each have shape `[N,128]`. Special tokens and field labels contextualize the body and are excluded from published rows. |
| Publication | The background worker encodes changed records, packs K/V and binds each row range to its source. A tick can acquire the completed generation once ready. Eligibility checks also run during refresh so revoked or superseded records cannot leak through the older bank. |
| Speech | The final causal audio state supplies a fresh query every tick. Gated cross-attention adds the evidence contribution to the speech state. The voice head and eight codec heads produce assistant output. Frozen Mimi decodes the waveform. |
| Other text | The byte GRU continues to encode role/concepts, SEARCH candidates and action descriptors. A preview can influence document selection. A validated passage can influence speech. Each has its own publication path. |

The verified pretrained backbone has 4,369,408 parameters. The pilot totals 88,238,470 policy parameters excluding frozen Mimi. The BERT weights, passage K/V projection, cross-attention and speech policy are trainable. During inference the entire policy runs with fixed weights. The staged trainer reconstructs eligible banks with gradients inside each training chunk. Dropout in the evidence backbone is zero for deterministic replay. [Training stages](../src/stages.py) · [Trajectory conditioning](../src/trajectory.py) · [Pinned pretrained release](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/tree/30b0a37ccaaa32f332884b96992754e246e48c5f)

**Text limits.** Full context spans the returned excerpt. The default 96-byte cap can cut a larger document before an exception. The configurable maximum of 320 body bytes leaves room for bounded typed fields within BERT's 512 positions. The uncased English tokenizer normalizes case and accents, and can map unfamiliar strings to the same unknown token. The source/version binding remains exact in the runtime. Spoken reproduction of opaque identifiers, especially ones distinguished by case alone, needs a separate precision path or tokenizer experiment. The swap panel covers digit transpositions.

**Checks.** The FP64 reference computes both unmasked attention layers explicitly and checks token-wise K/V. A last-character intervention changes the first token representation. Matched audio histories agree until publication, then differ in their codec logits. Another test holds the encoder worker while three audio ticks advance. Source, pin, revocation and revision tests exercise the runtime independently of passage relevance. These checks establish information flow. Held-out spoken-answer scores require trained speech and evidence weights. [Numerical reference](../evals/tensors.py) · [Timing and lifetime interventions](../evals/protocol.py) · [Audit result](../evals/evidence-01/report.json)
