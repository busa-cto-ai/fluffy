"""Create independent weekday schedules with both time values, deletions and old editions."""

import argparse
import fcntl
import random
from pathlib import Path

from src.admission import file_hash

from .corpus import ROOT, SERVICES, inventory
from .evidence import TextWorker, label_bank
from .listener_review import read
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .weekday_states import load

CONFIG = ROOT / "data/ordinary-fields.json"
EDITS = ("complete", "no-opening", "no-closing", "no-room")


def make_book(index, edition, edit, fit, cfg):
    name = "fit" if fit else "confirmation"
    rng = random.Random(f"ordinary-fields/{name}/{index}")
    split = "train" if fit else "development"
    clock = inventory(split, "opening")
    values = [
        rng.sample([t for t in clock if (t < "12:00") == morning], 4)
        for morning in (True, False)
    ]
    values.append(rng.sample(inventory(split, "room"), 4))
    forms = rng.choice(cfg[name + "_forms"])
    header = rng.choice(cfg[name + "_names"])
    order = rng.sample(range(3), 3)
    missing = EDITS.index(edit) - 1

    def block(title, value_index, active):
        lines = [
            forms[f].format(values[f][value_index])
            for f in order
            if not active or f != missing
        ]
        if index % 2:
            return title + ": " + ", ".join(lines)
        return ". ".join([title] + [s[:1].upper() + s[1:] for s in lines])

    current = block(header, edition, True)
    old = block(
        "Archived hours, withdrawn" if fit else "Superseded visitor information",
        2 + edition,
        False,
    )
    sections = [current]
    if index % 3 != 0:
        sections.append(old)
    sections.append("Visitor information for the " + SERVICES[index % 3])
    rng.shuffle(sections)
    body = ". ".join(sections) + "."
    gold = {}
    for d in range(5):
        for f in range(3):
            val = values[f][edition]
            if f == missing:
                gold[d, f] = None
                continue
            if body.count(val) != 1:
                raise ValueError("Ambiguous ordinary value")
            start = body.index(val)
            gold[d, f] = {"value": val, "span": [start, start + len(val)]}
    return body, gold


def prepare(run, device):
    cfg = read(CONFIG)
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    for name in ("fit", "confirmation"):
        path = run / ("ordinary-" + name + ".pt")
        prov = {
            "config": file_hash(CONFIG),
            "generator": file_hash(Path(__file__)),
            "split": name,
            "encoder": file_hash(BASE / "modernbert/model.safetensors"),
            "tokenizer": file_hash(BASE / "modernbert/tokenizer.json"),
        }
        if path.exists():
            if load(path)["provenance"] != prov:
                raise ValueError("Changed ordinary data")
            continue
        rows = []
        for i in range(cfg[name + "_schedules"]):
            for edition in (0, 1):
                for edit in EDITS:
                    body, gold = make_book(i, edition, edit, name == "fit", cfg)
                    x, g, off = worker.encode(
                        body, SERVICES[i % 3].capitalize() + " visitor schedule"
                    )
                    rows.append(
                        {
                            **label_bank(body, gold, x, g, off),
                            "episode": i,
                            "edition": edition,
                            "edit": edit,
                        }
                    )
        atomic_save({"rows": rows, "provenance": prov}, path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "ordinary-data.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(a.run, a.device)
