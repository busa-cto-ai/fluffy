"""Change which of two visible values is current without changing either number."""

import argparse
import fcntl
import random
from collections import Counter
from pathlib import Path

import torch

from src.admission import file_hash

from .binding_review import reader_path
from .corpus import ROOT, inventory, write_json
from .evidence import SpanPolicy, TextWorker
from .field_binding_data import CONFIG
from .listener_review import read
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .scope_reader import sentence_means
from .weekday_states import load


def notices(episode, panel, cfg):
    rng = random.Random(f"field-conflict/{episode}")
    field = episode % 3
    times = rng.sample(inventory("development", "opening"), 3)
    rooms = rng.sample(inventory("development", "room"), 2)
    # Opening and closing times can occur in either order, including overnight schedules.
    values = times[:2] + [rooms[0], rooms[1] if field == 2 else times[2]]
    fields = [0, 1, 2, field]
    order = rng.sample(range(4), 4)
    statuses = cfg["novel_status" if panel == "novel" else "status"]
    forms = cfg["novel_fields" if panel == "novel" else "fields"]
    combos = [
        (s, f)
        for s in range(len(statuses))
        for f in range(len(forms))
        if panel == "novel" or (s + f) % 4 == 0
    ]
    choices = [rng.choice(combos) for _ in fields]
    choices[3] = choices[field]
    for edit, a, b in (
        ("first", True, False),
        ("second", False, True),
        ("withdrawn", False, False),
        ("conflict", True, True),
    ):
        live = [True, True, True, b]
        live[field] = a
        lines = []
        for j in order:
            s, f = choices[j]
            lines.append(
                statuses[s][int(not live[j])]
                + ": every weekday, "
                + forms[f][fields[j]].format(values[j])
            )
        body = ". ".join(lines) + "."
        gold = []
        for i in range(3):
            active = [v for j, v in enumerate(values) if fields[j] == i and live[j]]
            span = None
            if len(active) == 1:
                (val,) = active
                if body.count(val) != 1:
                    raise ValueError("Ambiguous target offsets")
                start = body.index(val)
                span = {"value": val, "span": [start, start + len(val)]}
            gold.append(span)
        yield {
            "episode": episode,
            "edit": edit,
            "day": episode % 5,
            "field": field,
            "body": body,
            "spans": gold,
            "roles": [fields[j] for j in order],
            "status": [1 if live[j] else 2 for j in order],
        }


@torch.inference_mode()
def assess(model, rows, device):
    counts, status, fields = Counter(), Counter(), Counter()
    complete = {}
    for row in rows:
        x, g = row["x"][None].float().to(device), row["g"][None].to(device)
        bank = model.publish(x, g)
        day = torch.eye(5, device=device)[None, row["day"] : row["day"] + 1]
        target = row["field"]
        flags = []
        for i, gold in enumerate(row["spans"]):
            field = torch.eye(3, device=device)[None, i : i + 1]
            flags.append(
                model.extract(bank, day, field, row["body"], row["offsets"]) == gold
            )
        counts[row["edit"]] += flags[target]
        counts["untouched_fields"] += sum(v for j, v in enumerate(flags) if j != target)
        complete.setdefault(row["episode"], {})[row["edit"]] = flags[target]
        if hasattr(model, "binding"):
            means, _ = sentence_means(x, g)
            for y, pred in zip(
                row["status"],
                model.binding.status(means)[0].argmax(-1).tolist(),
                strict=True,
            ):
                status[f"{y}->{pred}"] += 1
            for y, pred in zip(
                row["roles"],
                model.binding.field(means)[0].argmax(-1).tolist(),
                strict=True,
            ):
                fields[f"{y}->{pred}"] += 1
    counts["both_opposites"] = sum(
        v["first"] and v["second"] for v in complete.values()
    )
    counts["all_edits"] = sum(all(v.values()) for v in complete.values())
    return {
        "books": len(complete),
        "counts": counts,
        "status_confusion": status,
        "field_confusion": fields,
    }


def run_controls(run, device):
    cfg = read(CONFIG)
    out = {}
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    for panel in ("crossed", "novel"):
        dest = run / ("conflict-" + panel + ".pt")
        prov = {
            "module": file_hash(Path(__file__)),
            "config": file_hash(CONFIG),
            "encoder": file_hash(BASE / "modernbert/model.safetensors"),
            "tokenizer": file_hash(BASE / "modernbert/tokenizer.json"),
        }
        if dest.exists():
            data = load(dest)
            if data["provenance"] != prov:
                raise ValueError("Changed conflict panel")
            rows = data["rows"]
        else:
            rows = []
            for episode in range(60):
                for row in notices(episode, panel, cfg):
                    x, g, off = worker.encode(row["body"], "Library visitor schedule")
                    rows.append({**row, "x": x, "g": g, "offsets": off})
            atomic_save({"rows": rows, "provenance": prov}, dest)
        out[panel] = {}
        for arm in ("baseline", "copy", "factored"):
            path = reader_path(run, arm)
            model = SpanPolicy.from_bundle(load(path)).eval().to(device)
            out[panel][arm] = {"reader": file_hash(path), **assess(model, rows, device)}
    write_json(ROOT / "results/field-binding-conflicts.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    with (args.run / "conflicts.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_controls(args.run, args.device)
