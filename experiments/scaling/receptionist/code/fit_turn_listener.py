"""Train one acoustic listener on intact and second-turn speech without handbook facts."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .callers import AcousticPolicy
from .corpus import WORK, write_json
from .refine_voice import atomic_save
from .voice import CODEC


def load(splits, second, device):
    tracks, labels, names = [], [], []
    hashes = {}
    for split in splits:
        src = WORK / "callers" / split
        path = src / ("second-turn.pt" if second else "features.pt")
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["manifest"] != file_hash(src / "manifest.json") or (
            second and data["codec"] != file_hash(CODEC)
        ):
            raise ValueError("Feature bank and source recordings do not match")
        hashes[split] = file_hash(path)
        tracks.extend(data["tracks"])
        labels.append(data["labels"])
        rows = (
            data["examples"]
            if second
            else json.loads((src / "manifest.json").read_text())
        )
        names.extend(r["id"] for r in rows)
    return (
        (
            pad_sequence(tracks, batch_first=True).to(device),
            torch.tensor([len(t) for t in tracks], device=device),
            torch.cat(labels).to(device),
        ),
        names,
        hashes,
    )


@torch.inference_mode()
def predictions(model, data):
    x, lengths, y = data
    outputs = []
    for start in range(0, len(x), 48):
        heads = model(x[start : start + 48], lengths[start : start + 48])
        outputs.append(torch.stack([v.argmax(-1) for v in heads], -1))
    return torch.cat(outputs) == y


def score(model, one, multi, names):
    model.eval()
    single = predictions(model, one)
    pair = predictions(model, multi)
    grouped = defaultdict(list)
    for name, ok in zip(names, pair.all(-1).tolist(), strict=True):
        grouped[name].append(ok)
    return {
        "canonical": int(single.all(-1).sum()),
        "second_turn": int(pair.all(-1).sum()),
        "second_turn_fields": pair.sum(0).tolist(),
        "all_three": sum(len(g) == 3 and all(g) for g in grouped.values()),
    }


def selection(row):
    # Weight the two acoustic conditions equally and prefer robust individual questions on ties.
    return (3 * row["canonical"] + row["second_turn"], row["all_three"])


def fit(parent, out, device, steps):
    torch.manual_seed(1973)
    original, _, o = load(("train", "train-extra"), False, device)
    paired, _, p = load(("train", "train-extra"), True, device)
    dev, _, d = load(("development",), False, device)
    multi, names, m = load(("development",), True, device)
    model = AcousticPolicy().to(device)
    model.load_state_dict(torch.load(parent, map_location="cpu", weights_only=True))
    teacher = AcousticPolicy().eval().to(device)
    teacher.load_state_dict(model.state_dict())
    with torch.no_grad():
        features, lengths, _ = original
        probs = [[] for _ in range(3)]
        for idx in range(0, len(features), 48):
            for store, output in zip(
                probs,
                teacher(features[idx : idx + 48], lengths[idx : idx + 48]),
                strict=True,
            ):
                store.append(output.softmax(-1))
        targets = [torch.cat(a) for a in probs]
    del teacher
    opt = torch.optim.AdamW(model.parameters(), lr=0.00005)
    provenance = {
        "steps": steps,
        "seed": 1973,
        "parent": file_hash(parent),
        "canonical_train": o,
        "second_train": p,
        "canonical_dev": d,
        "second_dev": m,
        "canonical_batch": 16,
        "second_batch": 32,
    }
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.pt"
    start = restore_checkpoint(last, model, opt, provenance) if last.exists() else 0
    if start:
        history = [
            row
            for row in json.loads((out / "fit.json").read_text())["history"]
            if row["step"] <= start
        ]
    else:
        history = [{"step": 0, **score(model, dev, multi, names)}]
        atomic_save(model.state_dict(), out / "listener.pt")
    best = max(map(selection, history))
    for step in range(start + 1, steps + 1):
        # Batch indices, input dropout and Transformer dropout replay at this step after recovery.
        torch.manual_seed(1973 + step)
        model.train()
        opt.zero_grad(set_to_none=True)
        for bank, n in ((original, 16), (paired, 32)):
            x, l, y = bank
            ix = torch.randint(len(y), (n,), device=device)
            output = model(F.dropout(x[ix], 0.06, True), l[ix])
            loss = sum(F.cross_entropy(v, y[ix, i]) for i, v in enumerate(output))
            if bank is original:
                loss += sum(
                    F.kl_div(v.log_softmax(-1), t[ix], reduction="batchmean")
                    for v, t in zip(output, targets, strict=True)
                )
            (loss * n / 48).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.param_groups[0]["lr"] = 0.000003 + 0.0000235 * (
            1 + math.cos(math.pi * step / steps)
        )
        opt.step()
        if step % 500 == 0 or step == steps:
            row = {"step": step, **score(model, dev, multi, names)}
            history.append(row)
            if selection(row) > best:
                best = selection(row)
                atomic_save(model.state_dict(), out / "listener.pt")
            tmp = out / "fit.tmp.json"
            write_json(
                tmp,
                {
                    "provenance": provenance,
                    "canonical_training_examples": len(original[0]),
                    "second_turn_training_examples": len(paired[0]),
                    "canonical_dev_examples": len(dev[0]),
                    "second_turn_dev_examples": len(multi[0]),
                    "history": history,
                },
            )
            tmp.replace(out / "fit.json")
            save_checkpoint(last, model, opt, step, provenance)
    print(
        "Completed", steps, "updates. Selected", max(history, key=selection), flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=10000)
    a = p.parse_args()
    if a.steps <= 0:
        p.error("--steps must be positive")
    fit(a.parent, a.out, a.device, a.steps)
