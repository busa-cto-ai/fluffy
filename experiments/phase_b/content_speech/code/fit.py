"""Fit a word-duration head and acoustic decoder on admitted single-word audio."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import Admission, file_hash
from src.codec import MimiCodec
from src.prepare import encode
from src.synthesis import BOOKS, START, ContentSpeech

from .prepare import PANEL


def fit(data, out, device, steps, seed, inventory=None):
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    out.mkdir(parents=True, exist_ok=False)
    rows = [
        json.loads(line) for line in (data / "manifest.jsonl").read_text().splitlines()
    ]
    words = [r["word"] for r in rows]
    if inventory is None:
        inventory = json.loads(PANEL.read_text())["train_words"]
    if words != inventory:
        raise ValueError("Training inventory differs from the reviewed panel")
    admitted = Admission()
    codec = MimiCodec(device)
    labels, prior, indices, positions, lengths = [], [], [], [], []
    for i, row in enumerate(rows):
        admitted.source(data, row, {"mono_target"}, {"train"})
        target, _ = encode(codec, data / row["wav"])
        target = target[: row["spoken_ticks"]].long()
        n = len(target)
        labels.append(target)
        prior.append(torch.cat([torch.full((1, BOOKS), START), target[:-1]]))
        indices.extend([i] * n)
        positions.extend(range(n))
        lengths.append(n)
    del codec
    config = {"words": words, "max_ticks": max(lengths)}
    model = ContentSpeech(**config).to(device)
    model.train()
    labels, prior = (torch.cat(a).to(device) for a in (labels, prior))
    indices, positions, duration = (
        torch.tensor(a, device=device) for a in (indices, positions, lengths)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    history = []
    for step in range(1, steps + 1):
        sample = torch.randint(len(labels), (96,), device=device)
        target = labels[sample]
        history_codes = prior[sample]
        # Occasionally remove frame feedback so rollout can recover from an error.
        masked = torch.rand(96, 1, device=device) < 0.15
        previous = torch.where(masked, START, history_codes)
        logits = model(
            model.content(indices[sample]), positions[sample], previous, target
        )
        loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
        loss = loss + F.cross_entropy(
            model.duration(model.content.weight), duration - 1
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 100 == 0 or step == steps:
            recovered = 0
            for word, codes in zip(words, labels.split(lengths), strict=True):
                prediction = torch.stack(
                    [c.flatten() for _, c in model.frames(model.content.weight[model.ids[word]][None])]
                )
                recovered += int(torch.equal(codes, prediction))
            history.append(
                {
                    "step": step,
                    "loss": float(loss.detach()),
                    "exact_word_code_sequences": recovered,
                }
            )
            print(history[-1], flush=True)
            if recovered == len(words):
                break
    checkpoint = out / "model.pt"
    torch.save(
        {
            "config": config,
            "weights": model.state_dict(),
            "language": "en",
            "voice": admitted.voice,
        },
        checkpoint,
    )
    (out / "fit.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "parameters": sum(p.numel() for p in model.parameters()),
                "training_words": len(words),
                "training_ticks": len(labels),
                "history": history,
                "checkpoint_sha256": file_hash(checkpoint),
                "manifest_sha256": file_hash(data / "manifest.jsonl"),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=43)
    a = parser.parse_args()
    fit(a.data, a.out, a.device, a.steps, a.seed)
