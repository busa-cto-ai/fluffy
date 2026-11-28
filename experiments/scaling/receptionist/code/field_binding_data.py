"""Scale wording independently for each sentence and reserve unseen combinations."""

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

CONFIG = ROOT / "data/field-binding.json"
PRIOR = Path("runs/receptionist-instruction-scope-01")
EDITS = ("current", "retired", "only-requested", "except-requested")


def editions(part, episode, cfg):
    if part not in ("train", "seen", "crossed", "novel"):
        raise ValueError(part)
    split = "train" if part == "train" else "development"
    rng = random.Random(f"binding-book/{split}/{episode}")
    values = sorted(rng.sample(inventory(split, "opening"), 2))
    values.append(rng.choice(inventory(split, "room")))
    order = rng.sample(range(3), 3)
    suffix = [rng.choice((True, False)) for _ in order]
    status = cfg["novel_status" if part == "novel" else "status"]
    fields = cfg["novel_fields" if part == "novel" else "fields"]
    combos = [
        (s, f)
        for s in range(len(status))
        for f in range(len(fields))
        if part == "novel" or (((s + f) % 4 == 0) == (part == "crossed"))
    ]
    choices = [rng.choice(combos) for _ in order]
    field = (episode // 5) % 3
    for edit in EDITS:
        flags = [
            edit == "current"
            or (edit == "only-requested" and j == field)
            or (edit == "except-requested" and j != field)
            for j in range(3)
        ]
        lines = []
        for j in order:
            s, f = choices[j]
            phrase = status[s][int(not flags[j])]
            fact = fields[f][j].format(values[j])
            line = (
                f"Every weekday, {fact} ({phrase})"
                if suffix[j]
                else f"{phrase}: every weekday, {fact}"
            )
            lines.append(line)
        body = ". ".join(lines) + "."
        spans = []
        for j, val in enumerate(values):
            if body.count(val) != 1:
                raise ValueError("Ambiguous value in generated book")
            a = body.index(val)
            spans.append(
                {"value": val, "span": [a, a + len(val)]} if flags[j] else None
            )
        yield {
            "episode": episode,
            "field": field,
            "day": episode % 5,
            "edit": edit,
            "body": body,
            "spans": spans,
            "values": values,
            "order": order,
            "current": flags,
            "combinations": choices,
        }


def prepare(run, device):
    cfg = read(CONFIG)
    for dest, source in (
        (run / "context", PRIOR / "context"),
        (run / "fit.pt", PRIOR / "fit.pt"),
    ):
        if not dest.exists():
            dest.symlink_to(source.resolve(), target_is_directory=source.is_dir())
        if dest.resolve() != source.resolve():
            raise ValueError(f"Mismatched parent {dest}")
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    for part in ("train", "seen", "crossed", "novel"):
        dest = run / ("authority-fit.pt" if part == "train" else part + ".pt")
        prov = {
            "module": file_hash(Path(__file__)),
            "config": file_hash(CONFIG),
            "encoder": file_hash(BASE / "modernbert/model.safetensors"),
            "tokenizer": file_hash(BASE / "modernbert/tokenizer.json"),
            "part": part,
        }
        if part == "train":
            prov["earlier_fit"] = file_hash(PRIOR / "authority-fit.pt")
        if dest.exists():
            if load(dest)["provenance"] != prov:
                raise ValueError("Changed field binding corpus")
            continue
        rows = list(load(PRIOR / "authority-fit.pt")["rows"]) if part == "train" else []
        for i in range(cfg["train_books" if part == "train" else "development_books"]):
            for row in editions(part, i, cfg):
                x, g, off = worker.encode(
                    row["body"], SERVICES[i % 3].capitalize() + " visitor schedule"
                )
                labels = label_bank(
                    row["body"], dict(enumerate(row["spans"])), x, g, off
                )["labels"]
                if any(
                    labels[j, 0].item() != row["order"].index(j)
                    for j in range(3)
                    if row["current"][j]
                ):
                    raise ValueError("Cross-sentence value")
                rows.append({**row, "x": x, "g": g, "offsets": off})
        atomic_save({"provenance": prov, "rows": rows}, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(args.run, args.device)
