"""Generate rule-level supervision separately from the plain-text inference input."""

import argparse
import random
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import DAYS, FIELDS, ROOT, SERVICES, inventory
from .evidence import TextWorker, label_bank
from .listener_review import read
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .weekday_states import load

DESIGN = ROOT / "data/governing-rules.json"
HEADINGS = {
    "fit": (
        (
            "Regular weekday timetable",
            "Usual hours on working days",
            "Standard schedule for weekday visits",
            "Every weekday by default",
        ),
        (
            "On {day} only",
            "The {day} exception",
            "{day} arrangements",
            "For visits on {day}",
        ),
        ("Expired schedule", "Earlier edition, superseded"),
    ),
    "development": (
        ("Usual weekday arrangements", "Weekday visitor schedule"),
        ("Specifically on {day}", "The schedule for {day}"),
        ("Previous arrangements, now withdrawn",),
    ),
}
CLAUSES = {
    "fit": (
        ("opening time is {}", "closing time is {}", "use room {}"),
        ("we open at {}", "we close at {}", "visitors use room {}"),
        ("opening at {}", "closing at {}", "meet in room {}"),
    ),
    "development": (
        ("doors open at {}", "doors close at {}", "report to room {}"),
        ("opening begins at {}", "closing is at {}", "go to room {}"),
    ),
}


def document(part, ep, layout, edit):
    if layout not in ("inline", "paragraph") or edit not in (
        "default",
        "exception",
        "moved",
        "deleted",
        "revised",
    ):
        raise ValueError("Unknown layout or edit")
    rng = random.Random(f"governing/{part}/{ep}")
    split = "train" if part == "fit" else part
    times = rng.sample(inventory(split, "opening"), 12)
    rooms = rng.sample(inventory(split, "room"), 6)
    template = rng.choice(CLAUSES[part])
    default, exception, archive = [rng.choice(group) for group in HEADINGS[part]]
    weekdays = rng.sample(range(5), 3)
    target, alternate, additional = weekdays
    missing = (ep // 3) % 3
    site = SERVICES[ep % 3]
    places = list(range(3))
    rng.shuffle(places)

    # Each pair of editions has fresh times, with independently assigned room values.
    def values(which):
        a, b = sorted(times[2 * which : 2 * which + 2])
        return [a, b, rooms[which]]

    base = values(0)
    if ep % 7 == 3:
        base[rng.randrange(3)] = None
    blocks = [("base", default, base)]
    inserts = []
    if edit != "default":
        d = alternate if edit == "moved" else target
        vals = values(3 if edit == "revised" else 1)
        if edit == "deleted":
            vals[missing] = None
        blocks.append(("day" + str(d), exception.format(day=DAYS[d]), vals))
    if ep % 4 == 2:
        inserts.append(
            ("day" + str(additional), exception.format(day=DAYS[additional]), values(4))
        )
    if ep % 3 != 0 or ep % 12 == 11:
        inserts.append(("archive", archive, values(2)))
    if ep % 12 == 11:
        blocks = []
    blocks += inserts
    # Sample priority by identity, before applying edits, to preserve relative order.
    order = {
        name: rng.random()
        for name in ("base", "archive", *("day" + str(i) for i in range(5)))
    }
    blocks.sort(key=lambda b: order[b[0]])
    notes = [
        f"Visitor information for the {site}",
        "An entry for a particular day replaces the entire weekday schedule",
    ]
    sentences = []
    owners = []
    fields = []
    leaders = {}
    spans = {}

    def add(text, owner, present):
        sentences.append(text)
        owners.append(owner)
        fields.append([int(i in present) for i in range(len(FIELDS))])

    for s in notes:
        add(s, -1, ())
    for identity, name, vals in blocks:
        anchor = len(sentences)
        leaders[identity] = anchor
        items = [
            (i, template[i].format(vals[i])) for i in places if vals[i] is not None
        ]
        if layout == "inline":
            add(
                name + ": " + ", ".join(v for _, v in items),
                anchor,
                [i for i, _ in items],
            )
            indices = [anchor] * len(items)
        else:
            add(name, anchor, ())
            indices = []
            for i, v in items:
                indices.append(len(sentences))
                add(v[:1].upper() + v[1:], anchor, (i,))
        for (i, _), ix in zip(items, indices, strict=True):
            spans[identity, i] = (ix, vals[i])
    body = ". ".join(sentences) + "."
    starts = []
    offset = 0
    for sent in sentences:
        starts.append(offset)
        offset += len(sent) + 2
    headings = []
    gold = {}
    for d in range(5):
        who = "day" + str(d)
        if who not in leaders:
            who = "base"
        headings.append(leaders.get(who, -1))
        for i in range(len(FIELDS)):
            span = spans.get((who, i))
            if span:
                ix, val = span
                start = starts[ix] + sentences[ix].index(val)
                gold[d, i] = {"value": val, "span": [start, start + len(val)]}
            else:
                gold[d, i] = None
    return {
        "site": site,
        "body": body,
        "gold": gold,
        "headings": headings,
        "owners": owners,
        "fields": fields,
        "target_day": target,
        "missing_field": missing,
    }


def cache(run, part, device):
    cfg = read(DESIGN)
    path = run / (part + ".pt")
    prov = {
        "part": part,
        "design": file_hash(DESIGN),
        "code": file_hash(Path(__file__)),
        "encoder": file_hash(BASE / "modernbert/model.safetensors"),
        "tokenizer": file_hash(BASE / "modernbert/tokenizer.json"),
    }
    if path.exists():
        if load(path)["provenance"] != prov:
            raise ValueError("Incompatible handbook cache")
        return
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    rows = []
    for ep in range(cfg[part + "_episodes"]):
        for layout in cfg["layouts"]:
            for edit in cfg["edits"]:
                q = document(part, ep, layout, edit)
                x, g, offsets = worker.encode(
                    q["body"], title=q["site"].capitalize() + " visitor schedule"
                )
                row = label_bank(q["body"], q["gold"], x, g, offsets)
                if int(g.max()) + 1 != len(q["owners"]):
                    raise ValueError("Text sentence boundaries changed")
                row.update(
                    episode=ep,
                    layout=layout,
                    edit=edit,
                    headings=torch.tensor(q["headings"]) + 1,
                    owners=torch.tensor(q["owners"]) + 1,
                    fields=torch.tensor(q["fields"], dtype=torch.float32),
                )
                rows.append(row)
    atomic_save({"provenance": prov, "rows": rows}, path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    for part in ("fit", "development"):
        cache(a.run, part, a.device)
