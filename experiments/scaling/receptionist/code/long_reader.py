"""Extend the same extractive reader on more independent, training-only schedules."""

import argparse
import json
import math
from pathlib import Path

import torch

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .corpus import WORK, write_json
from .evidence import SpanPolicy, collate, span_loss, validate


def fit(out, parent, device, steps=12000):
    seed = 357
    torch.manual_seed(seed)
    bundle = torch.load(parent, map_location="cpu", weights_only=True)
    name = bundle["encoder"]
    root = WORK / "banks" / name
    train = torch.load(root / "train.pt", weights_only=True) + torch.load(
        root / "train-extra.pt", weights_only=True
    )
    dev = torch.load(root / "development.pt", weights_only=True)
    model = SpanPolicy(bundle["inputs"]).to(device)
    model.load_state_dict(bundle["weights"])
    opt = torch.optim.AdamW(model.parameters(), lr=0.0003)
    provenance = {
        "seed": seed,
        "steps": steps,
        "batch_passages": 16,
        "device": device,
        "parent": file_hash(parent),
        "train_passages": len(train),
        "banks": {
            s: file_hash(root / (s + ".pt"))
            for s in ("train", "train-extra", "development")
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.pt"
    start = restore_checkpoint(last, model, opt, provenance) if last.exists() else 0
    summary = out / "fit.json"
    history = json.loads(summary.read_text())["history"] if start else []
    history = [r for r in history if r["step"] <= start]
    best = max((r["correct"] for r in history), default=-1)
    if not history:
        history.append({"step": 0, **validate(model, dev, device)})
        best = history[-1]["correct"]
        torch.save(
            {**bundle, "development_correct": best, "step": 0}, out / "reader.pt"
        )
    for step in range(start + 1, steps + 1):
        # All randomness is in batch selection. Sampling by absolute step
        # gives an identical continuation from each optimizer checkpoint.
        rng = torch.Generator().manual_seed(seed + step)
        batch = [train[i] for i in torch.randint(len(train), (16,), generator=rng)]
        x, g, targets, days, fields = collate(batch, device)
        loss = span_loss(model, x, g, targets, days, fields)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.param_groups[0]["lr"] = 0.00003 + 0.000135 * (
            1 + math.cos(math.pi * step / steps)
        )
        opt.step()
        if step % 500 == 0 or step == steps:
            result = {"step": step, **validate(model, dev, device)}
            history.append(result)
            if result["correct"] > best:
                best = result["correct"]
                temp = out / "reader.tmp"
                torch.save(
                    {
                        **bundle,
                        "weights": model.state_dict(),
                        "development_correct": best,
                        "step": step,
                    },
                    temp,
                )
                temp.replace(out / "reader.pt")
            temporary = out / "fit.tmp.json"
            write_json(temporary, {"provenance": provenance, "history": history})
            temporary.replace(summary)
            save_checkpoint(last, model, opt, step, provenance)
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    fit(args.out, args.parent, args.device, args.steps)
