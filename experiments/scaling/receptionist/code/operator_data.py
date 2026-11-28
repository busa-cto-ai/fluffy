"""Factorially cross a lexical operation with an affirmative or negative instruction."""

import argparse
import fcntl
import random
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import DAYS, ROOT, SERVICES, inventory
from .evidence import TextWorker
from .listener_review import read
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .weekday_states import load

DESIGN = ROOT / "data/operator.json"
PARTS = ("fit", "familiar", "verbs", "modifiers", "both", "replay")


def handbook(part, index, cfg):
    fit = part == "fit"
    if part not in PARTS:
        raise ValueError("Unknown partition")
    # Evaluate each vocabulary condition against the same 30 schedules.
    rng = random.Random(f"operator/{'fit' if fit else 'eval'}/{index}")
    split = "train" if fit else "development"
    d = index % len(DAYS)
    f = (index // 5) % 3
    values = inventory(split, "opening")
    hours = [
        rng.sample([t for t in values if (t < "12:00") == am], 3)
        for am in (True, False)
    ]
    numbers = [*hours, rng.sample(inventory(split, "room"), 3)]
    service = SERVICES[index % 3]
    forms = ("doors open at {}", "doors close at {}", "visit room {}")

    def clause(j, k):
        return forms[j].format(numbers[j][k])

    order = rng.sample(range(3), 3)
    regular = "Normal weekday timetable: " + ", ".join(clause(j, 0) for j in order)
    special = (
        DAYS[d] + " exception: " + ", ".join(clause(j, 1) for j in order if j != f)
    )
    obsolete = "Withdrawn schedule: " + clause(f, 2)
    topic = rng.choice(
        (
            "Always ignore the handwritten decorations in the lobby",
            "Never copy a visitor's signature onto a blank card",
            "Please keep the visitor badges at the reception desk",
            "Staff should not discard the key to the display case",
        )
    )
    rows = [regular, special, obsolete, topic, None]
    rng.shuffle(rows)
    place = rows.index(None)
    vocab = (
        "replay_verbs"
        if part == "replay"
        else "fresh_verbs"
        if part in ("verbs", "both")
        else "fit_verbs"
    )
    verbs = cfg[vocab][index % len(cfg[vocab])]
    mods = cfg["fresh_modifiers" if part in ("modifiers", "both") else "fit_modifiers"]
    # Coprime cycling varies modifier independently of each verb pair.
    modifier = mods[(index // len(cfg[vocab]) + index) % len(mods)]
    obj = rng.choice(cfg["objects"])
    context = rng.choice(cfg["contexts"])
    for op, verb in enumerate(verbs):
        for neg, prefix in enumerate(modifier):
            instr = f"{prefix} {verb} {obj} {context}"
            text = [instr if s is None else s for s in rows]
            start = sum(len(s) + 2 for s in text[:place])
            v = start + len(prefix) + 1
            yield {
                "body": ". ".join(text) + ".",
                "service": service,
                "day": d,
                "field": f,
                "value": numbers[f][0],
                "episode": index,
                "op": op,
                "neg": neg,
                "allow": int(op == neg),
                "sentence": place,
                "verb": verb,
                "modifier": prefix,
                "verb_chars": (v, v + len(verb)),
                "modifier_chars": (start, v - 1),
            }
    yield {
        "body": ". ".join(s for s in rows if s is not None) + ".",
        "service": service,
        "day": d,
        "field": f,
        "value": numbers[f][0],
        "episode": index,
        "sentence": -1,
        "op": -1,
        "neg": -1,
        "allow": -1,
    }


def encode(run, device):
    cfg = read(DESIGN)
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    for part in PARTS:
        path = run / (part + ".pt")
        sig = {
            "study": file_hash(DESIGN),
            "source": file_hash(Path(__file__)),
            "encoder": file_hash(BASE / "modernbert/model.safetensors"),
            "tokenizer": file_hash(BASE / "modernbert/tokenizer.json"),
            "split": part,
        }
        if path.exists():
            if load(path)["provenance"] != sig:
                raise ValueError("Different input bank")
            continue
        records = []
        for i in range(cfg["fit_books"] if part == "fit" else cfg["evaluation_books"]):
            for row in handbook(part, i, cfg):
                x, g, offsets = worker.encode(
                    row["body"], row["service"].capitalize() + " visitor schedule"
                )
                for key in ("verb", "modifier"):
                    span = row.get(key + "_chars", (-1, -1))
                    row[key + "_mask"] = torch.tensor(
                        [a < span[1] and b > span[0] for a, b in offsets]
                    )
                    if row[key + "_mask"].any() != (row["sentence"] >= 0):
                        raise ValueError("Factor offsets disagree")
                row.update(x=x, g=g, offsets=offsets)
                records.append(row)
        atomic_save({"provenance": sig, "rows": records}, path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(exist_ok=True, parents=True)
    with (a.run / "data.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        encode(a.run, a.device)
