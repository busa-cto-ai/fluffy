"""Adapt only the existing span reader to current versus superseded rules in one READ."""

import argparse
import json
import math
import random
from pathlib import Path

import torch

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .corpus import ROOT, SERVICES, WORK, schedule, write_json
from .evidence import SpanPolicy, TextWorker, collate, label_bank, span_loss, validate
from .passage_context import render, translate

DESIGN = ROOT / "data/passage-reader-fit.json"


def cache(directory, out, device):
    spec = json.loads(DESIGN.read_text())["fit"]
    worker = TextWorker("modern", device, directory=directory / "modernbert")
    out.mkdir(parents=True, exist_ok=True)
    for part, start, size in (
        ("fit", spec["first_episode"], spec["new_passages"]),
        (
            "calibration",
            spec["first_calibration_episode"],
            spec["calibration_passages"],
        ),
    ):
        dest = out / (part + ".pt")
        if dest.exists():
            raise FileExistsError(dest)
        rows = []
        for i in range(size):
            ep = start + i
            rng = random.Random(f"reader-context/{ep}")
            site = ep % len(SERVICES)
            title = f"{SERVICES[site].capitalize()} visitor schedule"
            original, keys = schedule("train", ep, 1, site)
            position = ("first", "middle", "last", "absent")[i % 4]
            body, shift = render("train", ep, original, rng.randint(2, 14), position)
            labels = {k: translate(v, shift) for k, v in keys.items()}
            x, g, offsets = worker.encode(body, title=title)
            rows.append(label_bank(body, labels, x, g, offsets))
        tmp = dest.with_suffix(".tmp")
        torch.save(rows, tmp)
        tmp.replace(dest)


def fit(parent, out, cache_dir, device):
    spec = json.loads(DESIGN.read_text())["fit"]
    regular_cache = WORK / "banks/modern"
    paths = [
        cache_dir / "fit.pt",
        cache_dir / "calibration.pt",
        regular_cache / "train.pt",
        regular_cache / "train-extra.pt",
        regular_cache / "development.pt",
    ]
    new, calibration, base, extra, ordinary = (
        torch.load(p, weights_only=True, map_location="cpu") for p in paths
    )
    base.extend(extra)
    provenance = {
        "design": file_hash(DESIGN),
        "parent": file_hash(parent),
        "banks": {str(p): file_hash(p) for p in paths},
        "seed": spec["seed"],
    }
    bundle = torch.load(parent, weights_only=True, map_location="cpu")
    torch.manual_seed(spec["seed"])
    model = SpanPolicy(bundle["inputs"]).to(device)
    model.load_state_dict(bundle["weights"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0002)
    out.mkdir(parents=True, exist_ok=True)
    last, log = out / "last.pt", out / "fit.json"
    start = (
        restore_checkpoint(last, model, optimizer, provenance) if last.exists() else 0
    )
    history = json.loads(log.read_text())["history"] if start else []
    history = [r for r in history if r["step"] <= start]

    # Immutable snapshots allow selection to be reconstructed even after a power loss.
    def assess(step):
        model.eval()
        v = {
            "step": step,
            "calibration": validate(model, calibration, device),
            "ordinary": validate(model, ordinary, device),
        }
        history.append(v)
        if step:
            dest = out / f"reader-{step:06d}.pt"
            tmp = dest.with_suffix(".tmp")
            torch.save(
                {
                    **bundle,
                    "weights": model.state_dict(),
                    "step": step,
                    "development_correct": v["ordinary"]["correct"],
                },
                tmp,
            )
            tmp.replace(dest)
        tmp = log.with_suffix(".tmp")
        write_json(tmp, {"provenance": provenance, "history": history})
        tmp.replace(log)
        save_checkpoint(last, model, optimizer, step, provenance)
        model.train()

    if not history:
        assess(0)
    for step in range(start + 1, spec["steps"] + 1):
        rng = random.Random(spec["seed"] + step)
        rows = rng.sample(new, spec["batch_new"]) + rng.sample(
            base, spec["batch_ordinary"]
        )
        x, g, y, day, field = collate(rows, device)
        loss = span_loss(model, x, g, y, day, field)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.param_groups[0]["lr"] = 0.00002 + 0.00009 * (
            1 + math.cos(math.pi * step / spec["steps"])
        )
        optimizer.step()
        if step % spec["checkpoint_interval"] == 0:
            assess(step)
    floor = history[0]["ordinary"]["correct"] - 6
    winner = max(
        (r for r in history if r["ordinary"]["correct"] >= floor),
        key=lambda r: (
            r["calibration"]["correct"],
            r["ordinary"]["correct"],
            -r["step"],
        ),
    )
    path = out / f"reader-{winner['step']:06d}.pt" if winner["step"] else parent
    write_json(
        out / "selection.json",
        {
            "minimum_ordinary_correct": floor,
            "selected": winner,
            "path": str(path),
            "sha256": file_hash(path),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("cache", "fit"))
    p.add_argument("directory", type=Path, help="Parent inference bundle")
    p.add_argument("cache", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.command == "cache":
        cache(a.directory, a.cache, a.device)
    elif a.out:
        fit(a.directory / "reader.pt", a.out, a.cache, a.device)
    else:
        p.error("fit requires --out")
