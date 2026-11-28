"""Fit a source-status classifier on frozen sentence vectors and package it with the original reader."""

import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .corpus import ROOT, SERVICES, WORK, schedule, write_json
from .evidence import SpanPolicy, TextWorker, sentence_features
from .passage_context import render, status_pair

SEED = 763


def examples(x, g, offsets, stale):
    ids = torch.arange(int(g.max()) + 1)
    members = ids[:, None] == g[None, :]
    features = sentence_features(x.float()[None], members[None])[0]
    starts = [offsets[i][0] for i in members.long().argmax(1)]
    target = torch.tensor([any(a <= p < b for a, b in stale) for p in starts])
    return features, target


def cache(directory, previous, dest, device):
    worker = TextWorker("modern", device, directory=directory / "modernbert")
    design = json.loads((ROOT / "data/passage-reader-fit.json").read_text())["fit"]
    packages = {}
    for training in (True, False):
        part = "fit" if training else "calibration"
        start = design["first_episode" if training else "first_calibration_episode"]
        pieces = []
        cached = torch.load(previous / (part + ".pt"), weights_only=True)
        for i, row in enumerate(cached):
            ep = start + i
            site = ep % len(SERVICES)
            original, _ = schedule("train", ep, 1, site)
            body, shift = render(
                "train",
                ep,
                original,
                random.Random(f"reader-context/{ep}").randint(2, 14),
                ("first", "middle", "last", "absent")[i % 4],
            )
            if body != row["body"]:
                raise ValueError("Cached training sample differs from its source")
            stale = (
                [(0, len(body))]
                if shift is None
                else [(0, shift), (shift + len(original), len(body))]
            )
            pieces.append(examples(row["x"], row["g"], row["offsets"], stale))
        # Parallel rule wording on both sides of a status swap prevents format alone from
        # distinguishing active and retired sentences on these training documents.
        for i in range(128 if training else 32):
            ep = (30000 if training else 40000) + i
            site = ep % len(SERVICES)
            body, keys = schedule("train", ep, 1, site)
            title = f"{SERVICES[site].capitalize()} visitor schedule"
            for text, _, stale in status_pair("train", ep, body, keys):
                pieces.append(examples(*worker.encode(text, title=title), stale))
        if training:
            for row in torch.load(WORK / "banks/modern/train.pt", weights_only=True):
                pieces.append(examples(row["x"], row["g"], row["offsets"], []))
        packages[part] = tuple(torch.cat(a) for a in zip(*pieces, strict=True))
    regular = []
    for i in range(80):
        ep = 50000 + i
        site = ep % len(SERVICES)
        body, _ = schedule("train", ep, 1, site)
        regular.append(
            examples(
                *worker.encode(
                    body, title=f"{SERVICES[site].capitalize()} visitor schedule"
                ),
                [],
            )[0]
        )
    packages["ordinary"] = torch.cat(regular)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    torch.save(packages, tmp)
    tmp.replace(dest)


def fit(parent, data, out, device, *, design=ROOT / "data/passage-status.json"):
    torch.manual_seed(SEED)
    b = torch.load(parent, map_location="cpu", weights_only=True)
    parent_model = SpanPolicy.from_bundle(b)
    full = SpanPolicy(b["inputs"], applicability=True)
    missing, extra = full.load_state_dict(parent_model.state_dict(), strict=False)
    assert set(missing) == {"superseded.weight", "superseded.bias"} and not extra
    gate = full.superseded.to(device)
    blocks = torch.load(data, weights_only=True)
    x, y = [t.to(device) for t in blocks["fit"]]
    vx, vy = [t.to(device) for t in blocks["calibration"]]
    ordinary = blocks["ordinary"].to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=0.0003)
    out.mkdir(parents=True, exist_ok=True)
    prov = {
        "seed": SEED,
        "parent": file_hash(parent),
        "features": file_hash(data),
        "design": file_hash(design),
        "train_sentences": len(x),
        "train_superseded": int(y.sum()),
        "trainable_parameters": sum(p.numel() for p in gate.parameters()),
    }
    last, log = out / "last.pt", out / "fit.json"
    start = restore_checkpoint(last, gate, opt, prov) if last.exists() else 0
    hist = (
        [r for r in json.loads(log.read_text())["history"] if r["step"] <= start]
        if start
        else []
    )
    for step in range(start + 1, 3001):
        ids = torch.randint(
            len(x), (128,), generator=torch.Generator().manual_seed(SEED + step)
        ).to(device)
        loss = F.binary_cross_entropy_with_logits(
            gate(x[ids]).squeeze(1), y[ids].float()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 250:
            continue
        with torch.inference_mode():
            pred = gate(vx).squeeze(1) >= 0
            good = int((pred & vy).sum())
            retained = int((~pred & ~vy).sum())
            hist.append(
                {
                    "step": step,
                    "excluded_superseded": good,
                    "superseded": int(vy.sum()),
                    "retained_applicable": retained,
                    "applicable": int((~vy).sum()),
                    "ordinary_false_exclusions": int((gate(ordinary) >= 0).sum()),
                    "ordinary_sentences": len(ordinary),
                }
            )
        model_path = out / f"reader-{step:06d}.pt"
        tmp = model_path.with_suffix(".tmp")
        torch.save(
            {
                **b,
                "weights": full.state_dict(),
                "applicability": True,
                "gate_step": step,
            },
            tmp,
        )
        tmp.replace(model_path)
        tmp_log = log.with_suffix(".tmp")
        write_json(tmp_log, {"provenance": prov, "history": hist})
        tmp_log.replace(log)
        save_checkpoint(last, gate, opt, step, prov)
    eligible = [r for r in hist if not r["ordinary_false_exclusions"]]
    if not eligible:
        write_json(
            out / "selection.json",
            {
                "selected": None,
                "reason": "Every snapshot excluded an ordinary calibration sentence",
            },
        )
        return
    winner = max(
        eligible,
        key=lambda r: (
            r["excluded_superseded"] / r["superseded"]
            + r["retained_applicable"] / r["applicable"],
            -r["step"],
        ),
    )
    path = out / f"reader-{winner['step']:06d}.pt"
    write_json(
        out / "selection.json",
        {"selected": winner, "path": str(path), "sha256": file_hash(path)},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("cache", "fit"))
    p.add_argument("directory", type=Path)
    p.add_argument("features", type=Path)
    p.add_argument("--previous", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.command == "cache" and a.previous:
        cache(a.directory, a.previous, a.features, a.device)
    elif a.command == "fit" and a.out:
        fit(a.directory / "reader.pt", a.features, a.out, a.device)
    else:
        p.error("cache requires --previous; fit requires --out")
