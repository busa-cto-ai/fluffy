---
license: mit
language:
  - en
library_name: pytorch
tags:
  - audio
  - speech-to-speech
  - information-retrieval
---

# Fluffy B4 visitor handbook

Fluffy B4 listens to an English question, generates a `SEARCH` query, chooses a document for `READ`, and speaks an answer from its contents. Replace the handbook and repeat the same recording to hear the answer change. The browser keeps capturing audio during retrieval and playback. [Recorded demo](https://busa-cto-ai.github.io/assets/fluffy/) · [Feasibility study](https://busa-cto-ai.github.io/editorial/fluffy/)

The seven PyTorch checkpoints contain **9.58M parameters fitted in stages** across the listeners, router, retrieval policy, passage reader and two speech heads. The model uses a single English output voice trained on synthetic Flite SLT speech. The checkpoints contain Fluffy's fitted components under the MIT license. The installer fetches the frozen Mimi codec from Kyutai (CC BY 4.0) and frozen BERT-Tiny from Google (Apache 2.0). [Mimi](https://huggingface.co/kyutai/moshiko-pytorch-bf16) · [BERT-Tiny](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2)

## Run locally

In a Python 3.12 environment on a CUDA machine:

```bash
git clone https://github.com/busa-cto-ai/fluffy.git
cd fluffy
python -m pip install -r requirements-audio.txt
python -m src.model_store download b4-handbook-v1
python -m experiments.phase_b.b4_retrieval.code.serve --model-dir models/weights/b4-handbook-v1 --port 9038
```

Open `http://127.0.0.1:9038/` and try “What time does the office open?”, “Where do I go to collect my badge?” or “What color light should I follow?”. Use the wording on screen. Switch to the updated or empty handbook and repeat the question. The loader verifies every component against the source repository's SHA-256 manifest.

## Evaluation and scope

On the original four-topic panel, B4 selected the correct source on 20 of 20 answerable trials using four repeated recordings. The three-question guided release replay produced the expected spoken fact or abstention on all nine question–handbook combinations. Free-form conversation, unrelated questions and unfamiliar pronunciations can produce misses or false triggers. Whisper was used offline to score rendered speech. [Evaluation and traces](https://github.com/busa-cto-ai/fluffy/tree/main/experiments/phase_b/b4_retrieval/results)
