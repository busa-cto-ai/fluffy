"""Paired, answer-supervised reader fits and CPU measurements on immutable published banks."""

import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from experiments.phase_b.b3_evidence.code.reader import passage
from experiments.phase_b.b3_evidence.code.span_reader import WordpiecePassage

from .common import FACTS, ROOT, SEEDS, WORK, dump, jsonl, passages, questions


class Reader(nn.Module):
    def __init__(self, mode, width=48):
        super().__init__()
        self.mode = mode
        self.q = nn.Linear(2, width)
        self.anchor = nn.Parameter(torch.randn(width) * 0.1)
        self.project = nn.Linear(512, 2 * width)
        self.answer = nn.Sequential(
            nn.Linear(3 * width, 96), nn.GELU(), nn.Linear(96, 3)
        )

    def publish(self, states, mask):
        k, v = self.project(states).chunk(2, -1)
        if self.mode == "token":
            return k.contiguous(), v.contiguous(), mask
        score = ((k @ self.anchor) / k.size(-1) ** 0.5).masked_fill(~mask, -torch.inf)
        return (torch.bmm(score.softmax(-1)[:, None], v).squeeze(1),)

    def read(self, audio, bank):
        q = self.q(audio)
        if self.mode == "token":
            k, v, mask = bank
            score = (k * (q + self.anchor)[:, None]).sum(-1) / q.size(-1) ** 0.5
            weights = score.masked_fill(~mask, -torch.inf).softmax(-1)
            value = torch.bmm(weights[:, None], v).squeeze(1)
        else:
            (value,) = bank
        return self.answer(torch.cat((q, value, q * value), -1))

    def forward(self, audio, states, mask):
        return self.read(audio, self.publish(states, mask))


def context(encoder, text):
    return encoder.contextual_states(passage(text, 0), 256, False)


def corpus(encoder, split):
    docs = list(passages(split))
    with torch.no_grad():
        vectors = [context(encoder, p["text"]).detach() for p in docs]
    lengths = torch.tensor([len(v) for v in vectors])
    states = pad_sequence(vectors, batch_first=True)
    mask = torch.arange(states.size(1))[None] < lengths[:, None]
    audio = torch.load(WORK / (split + "-audio.pt"), weights_only=True)["role"]
    qs = list(questions(split))
    labels = torch.tensor([p["labels"] for p in docs])
    return docs, qs, states, mask, audio, labels


def measure(reader, encoder, docs, audio):
    read_ms, encode_ms, bank_bytes = [], [], []
    with torch.inference_mode():
        for i in range(156):
            text = docs[i % 24]["text"]
            t = time.perf_counter_ns()
            vectors = context(encoder, text)
            bank = reader.publish(
                vectors[None], torch.ones(1, len(vectors), dtype=torch.bool)
            )
            b = time.perf_counter_ns()
            for j in range(8):
                q = audio[(i + j) % len(audio)][None]
                start = time.perf_counter_ns()
                reader.read(q, bank)
                if i >= 12:
                    read_ms.append((time.perf_counter_ns() - start) / 1e6)
            if i >= 12:
                encode_ms.append((b - t) / 1e6)
                bank_bytes.append(sum(v.numel() * v.element_size() for v in bank))
    pct = lambda values: {
        f"p{n}": round(float(np.percentile(values, n)), 4) for n in (50, 95, 99)
    }
    return {
        "cpu_threads": torch.get_num_threads(),
        "cached_read_ms": pct(read_ms),
        "publication_ms": pct(encode_ms),
        "bank_bytes": pct(bank_bytes),
        "read_measurements": len(read_ms),
        "publications": len(encode_ms),
    }


def run():
    torch.set_num_threads(1)
    encoder = WordpiecePassage(48, sentence=True).eval().requires_grad_(False)
    train = corpus(encoder, "train")
    test = corpus(encoder, "test")
    assert {p["text"] for p in train[0]}.isdisjoint(p["text"] for p in test[0])
    assert {q["text"] for q in train[1]}.isdisjoint(q["text"] for q in test[1])
    assert {q["voice"] for q in train[1]}.isdisjoint(q["voice"] for q in test[1])
    rows, stats = [], []
    for seed in SEEDS:
        for mode in ("pooled", "token") if seed != 29 else ("token", "pooled"):
            torch.manual_seed(seed)
            reader = Reader(mode)
            opt = torch.optim.AdamW(reader.parameters(), lr=0.001)
            docs, qs, states, mask, audio, labels = train
            roles = torch.tensor([q["role"] for q in qs])
            rng = torch.Generator().manual_seed(1000 + seed)
            for _ in range(650):
                qi = torch.randint(len(qs), (48,), generator=rng)
                di = torch.randint(len(docs), (48,), generator=rng)
                logits = reader(audio[qi], states[di], mask[di])
                loss = F.cross_entropy(logits, labels[di, roles[qi]])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.0)
                opt.step()
            reader.eval()
            torch.save(reader.state_dict(), WORK / f"{mode}-{seed}.pt")
            docs, qs, states, mask, audio, labels = test
            with torch.inference_mode():
                for i, p in enumerate(docs):
                    bank = reader.publish(states[i : i + 1], mask[i : i + 1])
                    batch = tuple(t.expand(len(qs), *t.shape[1:]) for t in bank)
                    scores = reader.read(audio, batch)
                    oracle = reader.read(
                        F.one_hot(torch.tensor([q["role"] for q in qs]), 2).float(),
                        batch,
                    )
                    for j, q in enumerate(qs):
                        rows.append(
                            {
                                "seed": seed,
                                "mode": mode,
                                "q": q["id"],
                                "doc": i,
                                "kind": p["kind"],
                                "family": p["family"],
                                "role": q["role"],
                                "expected": FACTS[p["labels"][q["role"]]],
                                "prediction": FACTS[int(scores[j].argmax())],
                                "oracle": FACTS[int(oracle[j].argmax())],
                            }
                        )
            stats.append(
                dict(
                    seed=seed,
                    mode=mode,
                    params=sum(p.numel() for p in reader.parameters()),
                    **measure(reader, encoder, docs, audio),
                )
            )
            print(seed, mode, "finished", flush=True)
    spoken = json.loads((ROOT / "results/audio.json").read_text())["voice"]
    for row in rows:
        row["spoken"] = spoken[row["prediction"]]["spoken"]
    jsonl(WORK / "reader-trials.jsonl", rows)
    jsonl(ROOT / "data/test-passages.jsonl", test[0])
    dump(ROOT / "results/reader-cost.json", stats)


if __name__ == "__main__":
    run()
