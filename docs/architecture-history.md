# Architecture history and design rationale

**Fluffy 0.3.** Working READ results and retained passages use pretrained bidirectional self-attention over the bounded excerpt and its typed source, title and section. [0.3 tensor contract](architecture.md)

**Fluffy 0.2.** The owned PyTorch pilot implements the context lifetimes below. The versioned contract lists each tensor, its writer, direct consumers, and the scope of the checks. 0.2 tensor contract (`git show fluffy-v0.2:src/fluffy/0.2/docs/architecture.md`) · Numerical audit (`git show fluffy-v0.2:src/fluffy/0.2/evals/context-01/report.json`)

## Fluffy 0.1 baseline

One causal Transformer advances on user audio and previously committed assistant output. Its state drives two decisions each tick: what to say and whether to launch a tool. Text enters through a bounded evidence memory. Policy implementation (`git show fluffy-v0.1-source:src/fluffy/0.1/fluffy/model.py`) · Pilot dimensions (`git show fluffy-v0.1-source:src/fluffy/0.1/experiments/pilot.json`)

| Specification | Fluffy 0.1 decision | Open question |
| --- | --- | --- |
| §3.1 Acoustic input | Frozen Mimi encodes 24 kHz mono audio into eight codes every 80 ms. User and assistant training tracks have separate encoder state. | Can short-lived precision features recover corrected names and digits under overlap and echo? |
| §3.2 Causal core | Twelve width-768 temporal blocks use grouped-query self-attention and a 128-tick window. | What session state must survive beyond the window? |
| §3.3 Speech output | A speech/silence head and within-frame GRU predict the primary code and seven residual codes. Mimi decodes the waveform. | Can the policy speak intelligibly and redirect mid-response? |
| §3.4 Tool actions | A snapshot worker decodes an argument for typed `SEARCH` or `READ`. The fixture supports two shipment IDs. | How should the decoder copy unfamiliar IDs from speech? |
| §3.5 Evidence | A byte GRU produces keys and values for up to two excerpts of 96 bytes each. Source identity contributes to the keys. Gated cross-attention reads them on the speech branch after the final temporal block. | Does the trained voice select the right source when both contain plausible facts? |
| §3.6 State ownership | The session owns the audio clock and causal cache. Workers publish evidence under request IDs, revisions and document versions. | How should actual playout and learned corrections determine which output was committed? |

The pilot has **83,222,663 trainable policy parameters** and **79,308,609 frozen codec parameters**. The earlier live Moshiko reference supplied a comparison for duplex behavior. The owned policy starts from random weights. Configuration and accounting (`git show fluffy-v0.1-source:src/fluffy/0.1/README.md`)

<a id="proposed-context-lifetimes"></a>

## Context lifetimes in Fluffy 0.2

The text side keeps an explicit account of the role, reference knowledge and available evidence. The speech side carries the history needed to understand the next utterance. The same causal policy uses both. Fluffy 0.2 implements the following write and read rules. Learning to use them remains a Phase B experiment. [Dialogue state in §5.4](../Retargetable_Speech_Native_Tool_Models_Consolidated_v0.2.md#54-dialogue-state-organization)

| Context | Who writes it and when it changes | What the policy uses it for |
| --- | --- | --- |
| Standing role and domain concepts | The application publishes a versioned role and domain pack, with a bounded active selection of definitions and conventions. These survive tool calls and topic changes. | Both speech and action can consult role and terminology. The runtime enforces actual permissions. |
| Retained reference facts | An explicit retention policy can pin a selected passage across lookups. Store its stable source, section, version, scope and freshness rule. Recheck on source change, expiry or access change. | Reuse supporting knowledge after the originating search slot has been recycled. Keep a retained fact replaceable when its source changes. |
| Search and read working context | The tool runtime owns the bounded search history and currently eligible excerpts. New searches, revisions and evictions change this view. | The action worker selects a document from its description. The voice reads the selected passages for the current answer. |
| Spoken conversation | The audio loop advances a bounded dialogue state from user speech and committed assistant output. A recurrent summary provides a path beyond the temporal window for learning referents, commitments, corrections and unfinished turns. Reset it at session end for this pilot. | Understand “the other one,” recall a promise, or resume an interrupted explanation. Preserve the distinction between what was said and what a current source supports. |

**First integration.** Let the current dialogue state independently query a standing text bank and an active evidence bank. Give them separate gates and capacity budgets so a large retrieval cannot evict the role. Within the standing bank, reserve space for the application role and tag retained facts as source material with their own quota. Publish both as versioned K/V snapshots off the audio clock. At each tick the speech head sees the snapshots eligible at its cutoff; the action branch also gets standing role context and the separate search directory. The dialogue summary updates causally from speech history. An ordinary `READ` writes working evidence. Pinning a fact requires an explicit retention decision, and editing a role requires an application update. A pin stores the stable source reference because the one-byte search address can be reused. [Tool protocol](tool-protocol.md#publish-a-complete-evidence-view-for-the-voice)

**Acceptance conversation.** Ask the assistant to compare two plans after checking their current terms. Interrupt it, switch topics long enough to exceed the audio window and recycle the original search slot. Then say “Go back to the cheaper one.” Conversational memory should recover the pending comparison and its referent. If the price has since changed, the answer should use a current source and acknowledge any earlier quote. The role and terminology should remain consistent throughout. Independently remove the dialogue summary, standing context and current evidence on matched replays. Score reference resolution, role adherence and freshness of the spoken fact separately.
