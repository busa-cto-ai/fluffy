"""Fit acoustic question recognition and the added fixed-voice fact/abstention units."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.phase_b.b2_duplex.code.fit import extract
from experiments.phase_b.b2_duplex.code.listener import Listener
from experiments.phase_b.content_speech.code.fit import fit
from src.admission import file_hash
from src.codec import MimiCodec

from .data import INTENTS, SPOKEN


def train(data, out, device):
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(72)
    rng = np.random.default_rng(72)
    codec = MimiCodec(device)
    x, n, y = extract(codec, data / "train", "train", rng, INTENTS)
    model = Listener(x.shape[-1], classes=len(INTENTS)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(520):
        idx = torch.randint(len(y), (64,), device=device)
        loss = F.cross_entropy(model(F.dropout(x[idx], 0.1, True), n[idx]), y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    path = out / "questions.pt"
    torch.save(
        {"inputs": x.shape[-1], "intents": INTENTS, "weights": model.state_dict()}, path
    )
    with torch.no_grad():
        state = model.representation(x, n)
        # The grounding fit consumes only representations of admitted TRAIN recordings.
        torch.save(
            {
                "states": state.cpu(),
                "labels": y.cpu(),
                "listener": file_hash(path),
                "manifest": file_hash(data / "train/manifest.jsonl"),
            },
            out / "train-states.pt",
        )
        xt, nt, yt = extract(codec, data / "test", "test", rng, INTENTS)
        pred = model(xt, nt).argmax(1)
        (out / "questions.json").write_text(
            json.dumps(
                {
                    "checkpoint": file_hash(path),
                    "seed": 72,
                    "train_examples": len(y),
                    "heldout_targets": yt.tolist(),
                    "heldout_predictions": pred.tolist(),
                    "intents": INTENTS,
                },
                indent=2,
            )
            + "\n"
        )
    del x, codec, model
    fit(data / "voice", out / "voice", device, 1800, 72, list(SPOKEN))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--voice-only",
        action="store_true",
        help="Fit the seven response units from DATA/voice",
    )
    a = p.parse_args()
    if a.voice_only:
        fit(a.data / "voice", a.out, a.device, 1800, 72, list(SPOKEN))
    else:
        train(a.data, a.out, a.device)
