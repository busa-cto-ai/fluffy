"""Learn when a spoken turn uses evidence, including the B2 no-tool training controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.phase_b.b2_duplex.code.fit import extract
from experiments.phase_b.b2_duplex.code.listener import LABELS, Listener
from src.admission import file_hash
from src.codec import MimiCodec

from .data import INTENTS


def router():
    return nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 1))


def train(
    data, duplex_data, questions, direct, out, device, contextual=False, temporal=False
):
    torch.manual_seed(31)
    rng = np.random.default_rng(31)
    codec = MimiCodec(device)
    listeners = []
    for path, classes in [(questions, len(INTENTS)), (direct, len(LABELS))]:
        saved = torch.load(path, weights_only=True, map_location="cpu")
        net = Listener(saved["inputs"], classes=classes).to(device).eval()
        net.load_state_dict(saved["weights"])
        listeners.append(net)
    examples = []
    lengths = []
    targets = []
    with torch.no_grad():
        for root, labels in [(data, INTENTS), (duplex_data, LABELS)]:
            x, n, y = extract(
                codec, root / "train", "train", rng, labels, contextual=contextual
            )
            if temporal:
                examples.append(x)
                lengths.append(n)
            else:
                examples.append(
                    torch.cat([net.representation(x, n) for net in listeners], -1)
                )
            targets.append(
                y.ne(INTENTS.index("other"))
                if labels == INTENTS
                else torch.zeros_like(y, dtype=torch.bool)
            )
    if temporal:
        longest = max(item.shape[1] for item in examples)
        examples = [
            F.pad(item, (0, 0, 0, longest - item.shape[1])) for item in examples
        ]
        lengths = torch.cat(lengths)
    x = torch.cat(examples)
    y = torch.cat(targets)
    pos = torch.where(y)[0]
    neg = torch.where(~y)[0]
    model = (
        Listener(x.shape[-1], classes=1).to(device) if temporal else router().to(device)
    )
    if temporal:
        model.project.load_state_dict(listeners[0].project.state_dict())
        model.temporal.load_state_dict(listeners[0].temporal.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(800):
        i = torch.cat(
            [a[torch.randint(len(a), (48,), device=device)] for a in (pos, neg)]
        )
        batch = F.dropout(x[i], 0.2, True)
        logits = model(batch, lengths[i]) if temporal else model(batch)
        loss = F.binary_cross_entropy_with_logits(logits.flatten(), y[i].float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    out.mkdir(parents=True, exist_ok=False)
    torch.save(
        {
            "questions": file_hash(questions),
            "direct": file_hash(direct),
            "temporal": temporal,
            "weights": model.state_dict(),
        },
        out / "route.pt",
    )
    (out / "fit.json").write_text(
        json.dumps(
            {
                "seed": 31,
                "steps": 800,
                "contextual": contextual,
                "temporal": temporal,
                "positive": len(pos),
                "negative": len(neg),
                "train_manifests": [
                    file_hash(r / "train/manifest.jsonl") for r in (data, duplex_data)
                ],
                "weights": file_hash(out / "route.pt"),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("work/b3-data"))
    p.add_argument("--duplex-data", type=Path, default=Path("work/b2-expanded"))
    p.add_argument(
        "--questions", type=Path, default=Path("runs/b3-audio-01/questions.pt")
    )
    p.add_argument("--direct", type=Path, default=Path("runs/b2-duplex-01/listener.pt"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--contextual", action="store_true")
    p.add_argument("--temporal", action="store_true")
    a = p.parse_args()
    train(
        a.data,
        a.duplex_data,
        a.questions,
        a.direct,
        a.out,
        a.device,
        a.contextual,
        a.temporal,
    )
