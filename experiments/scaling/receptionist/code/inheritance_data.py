"""Paired handbook editions with opposite policies for missing details."""

import argparse
import fcntl
import random
from collections import Counter
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import ROOT
from .evidence import TextWorker, label_bank
from .governing_data import document
from .governing_language import LANGUAGE, edited_document
from .listener_review import read
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .weekday_states import load

DESIGN = ROOT / "data/inheritance.json"


def pair(part, index, layout, design, language):
    fit = part == "fit"
    ep = (79000 if fit else 109000) + index
    split = "fit" if fit else "development"
    edit = ("deleted", "deleted", "deleted", "revised", "moved", "default")[index % 6]
    if index % 4 == 0:
        src = document(split, ep, layout, edit)
    else:
        src = edited_document(ep, layout, edit, "fit" if fit else "fresh", 2, language)
    headings = src["headings"]
    base = Counter(headings).most_common(1)[0][0]
    ordinary_day = headings.index(base)
    rules = [base] + [h if h != base else -1 for h in headings]
    original = src["body"].rstrip(".").split(". ")
    # Move the directive independently of its meaning, always outside a rule block.
    rng = random.Random(f"inherit/{part}/{index}")
    instruction = rng.choice(design[part])
    order = [k for k in range(len(original)) if k != 1]
    before = rng.choice(
        [0, len(order)] + [order.index(h) for h in set(headings) if h >= 0]
    )
    order.insert(before, 1)
    # For each rule store a categorical sentence pointer per factual field, including null.
    targets = []
    for anchor in rules:
        for f in range(3):
            positions = [
                i
                for i, v in enumerate(src["fields"])
                if anchor >= 0 and src["owners"][i] == anchor and v[f]
            ]
            if len(positions) > 1:
                raise ValueError("More than one value for the same rule and field")
            targets.append(order.index(positions[0]) + 1 if positions else 0)
    for permit in (0, 1):
        body = (
            ". ".join(instruction[permit] if k == 1 else original[k] for k in order)
            + "."
        )
        gold = {}
        flips = []
        for (day, field), value in src["gold"].items():
            inherited = (
                headings[day] != base
                and value is None
                and src["gold"][ordinary_day, field] is not None
            )
            flips.append(inherited)
            if inherited and permit:
                value = src["gold"][ordinary_day, field]
            if value:
                val = value["value"]
                if body.count(val) != 1:
                    raise ValueError("Ambiguous factual value in paired handbook")
                a = body.index(val)
                value = {"value": val, "span": [a, a + len(val)]}
            gold[day, field] = value
        yield (
            body,
            gold,
            {
                "site": src["site"],
                "episode": ep,
                "layout": layout,
                "edit": edit,
                "permit": permit,
                "anchors": torch.tensor(
                    [order.index(h) + 1 if h >= 0 else 0 for h in rules]
                ),
                "pointers": torch.tensor(targets).view(6, 3),
                "policy_sentence": before + 1,
                "flips": torch.tensor(flips),
            },
        )


def build(run, device):
    cfg, language = read(DESIGN), read(LANGUAGE)
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    for part, n in (
        ("fit", cfg["train_schedules"]),
        ("development", cfg["development_schedules"]),
    ):
        path = run / (part + ".pt")
        provenance = {
            k: file_hash(p)
            for k, p in {
                "design": DESIGN,
                "generator": Path(__file__),
                "language": LANGUAGE,
                "schedule": ROOT / "code/governing_data.py",
                "rewrite": ROOT / "code/governing_wording.py",
                "variant": ROOT / "code/governing_language.py",
                "encoder": BASE / "modernbert/model.safetensors",
                "tokenizer": BASE / "modernbert/tokenizer.json",
            }.items()
        }
        if path.exists():
            if load(path)["provenance"] != provenance:
                raise ValueError("Handbook inputs changed")
            continue
        rows = []
        for i in range(n):
            for layout in ("inline", "paragraph"):
                for body, gold, info in pair(part, i, layout, cfg, language):
                    x, g, offsets = worker.encode(
                        body, title=info["site"].capitalize() + " visitor schedule"
                    )
                    rows.append({**label_bank(body, gold, x, g, offsets), **info})
        atomic_save({"provenance": provenance, "rows": rows}, path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    with (a.run / "data.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build(a.run, a.device)
