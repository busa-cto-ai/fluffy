# Architecture

One causal Transformer advances on user audio and previously committed assistant output. Its state drives two decisions each tick: what to say and whether to launch a tool. Text enters through a bounded evidence memory. [Policy implementation](../../experiments/phase_b/remote_policy/code/model.py) · [Pilot dimensions](../../experiments/phase_b/remote_policy/data/pilot.json)

| Specification | Fluffy 0.1 decision | Open question |
| --- | --- | --- |
| §3.1 Acoustic input | Frozen Mimi encodes 24 kHz mono audio into eight codes every 80 ms. User and assistant training tracks have separate encoder state. | Can short-lived precision features recover corrected names and digits under overlap and echo? |
| §3.2 Causal core | Twelve width-768 temporal blocks use grouped-query self-attention and a 128-tick window. | What session state must survive beyond the window? |
| §3.3 Speech output | A speech/silence head and within-frame GRU predict the primary code and seven residual codes. Mimi decodes the waveform. | Can the policy speak intelligibly and redirect mid-response? |
| §3.4 Tool actions | A snapshot worker decodes an argument for typed `SEARCH` or `READ`. The fixture supports two shipment IDs. | How should the decoder copy unfamiliar IDs from speech? |
| §3.5 Evidence | A byte GRU produces keys and values for up to two excerpts of 96 bytes each. Source identity contributes to the keys. Gated cross-attention reads them on the speech branch after the final temporal block. | Does the trained voice select the right source when both contain plausible facts? |
| §3.6 State ownership | The session owns the audio clock and causal cache. Workers publish evidence under request IDs, revisions and document versions. | How should actual playout and learned corrections determine which output was committed? |

The pilot has **83,222,663 trainable policy parameters** and **79,308,609 frozen codec parameters**. The earlier live Moshiko reference supplied a comparison for duplex behavior. The owned policy starts from random weights. [Configuration and accounting](../../experiments/phase_b/remote_policy/README.md)
