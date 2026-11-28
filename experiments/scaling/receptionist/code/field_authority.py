"""Hold values fixed while changing which weekday schedule fields are current."""

import argparse
import fcntl
import random
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import ROOT, SERVICES, inventory
from .evidence import TextWorker
from .listener_review import read
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .weekday_states import load

DESIGN = ROOT / "data/field-authority.json"


def editions(part, index, design):
    if part not in ("fit", "confirmation"):
        raise ValueError(part)
    rng = random.Random(f"field-authority/{part}/{index}")
    split = "train" if part == "fit" else "development"
    times = sorted(rng.sample(inventory(split, "opening"), 2))
    values = times + [rng.choice(inventory(split, "room"))]
    status = rng.choice(design[part + "_status"])
    forms = rng.choice(design[part + "_fields"])
    order = rng.sample(range(3), 3)
    field = (index // 5) % 3
    for name, flags in (
        ("current", [True] * 3),
        ("retired", [False] * 3),
        ("only-requested", [j == field for j in range(3)]),
        ("except-requested", [j != field for j in range(3)]),
    ):
        lines = [
            status[0 if flags[j] else 1]
            + ": every weekday, "
            + forms[j].format(values[j])
            for j in order
        ]
        body = ". ".join(lines) + "."
        spans = []
        for val, live in zip(values, flags, strict=True):
            a = body.index(val)
            spans.append({"value": val, "span": [a, a + len(val)]} if live else None)
        yield {
            "episode": index,
            "day": index % 5,
            "field": field,
            "edit": name,
            "body": body,
            "spans": spans,
            "available": torch.tensor(flags),
        }


def prepare(run, device):
    cfg = read(DESIGN)
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    for part in ("fit", "confirmation"):
        dest = run / ("authority-" + part + ".pt")
        prov = {
            "split": part,
            "config": file_hash(DESIGN),
            "module": file_hash(Path(__file__)),
            "encoder": file_hash(BASE / "modernbert/model.safetensors"),
            "tokenizer": file_hash(BASE / "modernbert/tokenizer.json"),
        }
        if dest.exists():
            if load(dest)["provenance"] != prov:
                raise ValueError("Changed authority corpus")
            continue
        rows = []
        for i in range(cfg[part + "_books"]):
            for r in editions(part, i, cfg):
                x, g, off = worker.encode(
                    r["body"], SERVICES[i % 3].capitalize() + " visitor schedule"
                )
                rows.append({**r, "x": x, "g": g, "offsets": off})
        atomic_save({"rows": rows, "provenance": prov}, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "authority-data.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(a.run, a.device)
