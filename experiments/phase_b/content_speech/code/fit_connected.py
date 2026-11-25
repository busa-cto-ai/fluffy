"""Fit contextual word durations and Mimi codes on unbroken sentence recordings."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import Admission, file_hash
from src.codec import MimiCodec
from src.prepare import encode
from src.synthesis import BOOKS, START, ContentSpeech

from .sentences import CONNECTED


def fit(data, out, steps, device, width):
    torch.manual_seed(43)
    torch.set_float32_matmul_precision("high")
    panel = json.loads((CONNECTED / "panel.json").read_text())
    rows = list(map(json.loads, (data / "manifest.jsonl").read_text().splitlines()))
    if [r["text"] for r in rows] != panel["train"]:
        raise ValueError("Training manifest differs from frozen phrase split")
    admission, codec = Admission(), MimiCodec(device)
    words = panel["train_words"]
    contexts, durations, positions, segments, codes, histories = [], [], [], [], [], []
    for row in rows:
        admission.source(data, row, {"mono_target"}, {"train"})
        target, _ = encode(codec, data / row["wav"])
        target = target[: row["ends"][-1]].long()
        ids = [words.index(w) for w in row["text"].lower().split()]
        padded = [len(words), *ids, len(words)]
        start = 0
        for j, end in enumerate(row["ends"]):
            n = end - start
            segments.extend([len(durations)] * n)
            contexts.append(padded[j : j + 3])
            durations.append(n)
            positions.extend(range(n))
            start = end
        codes.append(target)
        histories.append(torch.cat([torch.full((1, BOOKS), START), target[:-1]]))
    del codec
    config = {
        "words": words,
        "connected": True,
        "max_ticks": max(durations),
        "width": width,
    }
    model = ContentSpeech(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    codes, histories = [torch.cat(x).to(device) for x in (codes, histories)]
    contexts, durations, positions, segments = [
        torch.tensor(x, device=device)
        for x in (contexts, durations, positions, segments)
    ]
    out.mkdir(parents=True, exist_ok=False)
    history = []
    for step in range(1, steps + 1):
        sample = torch.randint(len(codes), (160,), device=device)
        middle = segments[sample]
        raw = model.content.weight
        table = torch.cat([raw, raw.new_zeros(1, raw.shape[1])])
        vectors = table[contexts[middle]]
        content = model.combine_neighbors(*vectors.unbind(1))
        previous = torch.where(
            torch.rand(len(sample), 1, device=device) < 0.20, START, histories[sample]
        )
        # Alternate teacher depth and generated depth so higher books see rollout mistakes.
        teacher = codes[sample] if step % 4 else None
        logits = model(content, positions[sample], previous, teacher)
        token_loss = F.cross_entropy(logits.flatten(0, 1), codes[sample].flatten())
        loss = token_loss + F.cross_entropy(
            model.duration(content), durations[middle] - 1
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == steps or step % 250 == 0:
            history.append(
                {"step": step, "sample_token_loss": float(token_loss.detach())}
            )
            print(history[-1], flush=True)
    path = out / "model.pt"
    torch.save(
        {
            "config": config,
            "weights": model.state_dict(),
            "language": "en",
            "voice": admission.voice,
        },
        path,
    )
    (out / "fit.json").write_text(
        json.dumps(
            {
                "seed": 43,
                "steps": steps,
                "phrase_count": len(rows),
                "training_ticks": len(codes),
                "parameters": sum(p.numel() for p in model.parameters()),
                "checkpoint_sha256": file_hash(path),
                "manifest_sha256": file_hash(data / "manifest.jsonl"),
                "history": history,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--width", type=int, default=128)
    a = parser.parse_args()
    fit(a.data, a.out, a.steps, a.device, a.width)
