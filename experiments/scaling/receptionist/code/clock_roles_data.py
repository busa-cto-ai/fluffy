"""Generate matched day schedules in which a middle time changes from closing to opening."""

import argparse
import fcntl
import hashlib
import random
from functools import cache
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import ROOT, SERVICES, inventory
from .evidence import TextWorker, label_bank
from .field_binding_data import CONFIG
from .listener_review import read
from .placement_data import DESIGN as PLACEMENT
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .scope_reader import sentence_means
from .weekday_states import load

DESIGN = ROOT / "data/clock-roles.json"
PRIOR_RUN = Path("runs/receptionist-authority-placement-01")
EDITS = ("current", "opening-withdrawn", "closing-withdrawn", "both-withdrawn")


@cache
def inventory_for(style):
    cfg, rules, prior = read(DESIGN), read(CONFIG), read(PLACEMENT)
    basic = rules["status"] + prior["additional_train_status"]
    fields = rules["fields"] + prior["additional_train_fields"]
    if style == "narrow":
        return basic, fields
    if style == "broad":
        return basic + cfg["train_authority"], fields
    if style == "fresh":
        return cfg["development_authority"], cfg["development_fields"]
    raise ValueError(style)


def editions(split, episode, style):
    if split not in ("train", "development") or (split == "train" and style == "fresh"):
        raise ValueError("Invalid wording or value partition")
    pair_rng = random.Random(f"desk-role/{split}/{episode // 2}")
    clocks = sorted(pair_rng.sample(inventory(split, "opening"), 3))
    room = pair_rng.choice(inventory(split, "room"))
    # The twins share literal values and validity flags. Their wording and order vary independently.
    room_active = [pair_rng.choice((True, False)) for _ in EDITS]
    rng = random.Random(f"desk-text/{split}/{episode}")
    statuses, fields = inventory_for(style)
    # Draw once per field so choosing a wider inventory preserves all other random choices.
    notices = [statuses[rng.randrange(2**24) % len(statuses)] for _ in range(3)]
    facts = [rng.choice(fields)[f] for f in range(3)]
    order = rng.sample(range(3), 3)
    pattern = [rng.randrange(3) for _ in range(3)]
    for edit_no, edit in enumerate(EDITS):
        active = [edit_no in (0, 2), edit_no in (0, 1), room_active[edit_no]]
        for clock_role in range(2):
            values = clocks[clock_role : clock_role + 2] + [room]
            lines = []
            for f in order:
                notice = notices[f][int(not active[f])]
                fact = facts[f].format(values[f])
                if pattern[f] == 0:
                    lines.append(f"{notice}: every weekday, {fact}")
                elif pattern[f] == 1:
                    lines.append(f"Every weekday, {fact} ({notice})")
                else:
                    lines.append(f"For weekday visits, {fact} — {notice}")
            body = ". ".join(lines) + "."
            spans = []
            for value in values:
                if body.count(value) != 1:
                    raise ValueError("Ambiguous clock or room")
                a = body.index(value)
                spans.append({"value": value, "span": [a, a + len(value)]})
            yield {
                "book": episode,
                "edit": edit,
                "role": clock_role,
                "order": order,
                "active": active,
                "body": body,
                "full": spans,
                "gold": [
                    s if yes else None for s, yes in zip(spans, active, strict=True)
                ],
            }


def prepare(run, device):
    cfg = read(DESIGN)
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    for style in ("narrow", "broad"):
        dest = run / (style + ".pt")
        prov = {
            k: file_hash(p)
            for k, p in {
                "generator": Path(__file__),
                "protocol": DESIGN,
                "placement": PLACEMENT,
                "vocabulary": CONFIG,
                "encoder": BASE / "modernbert/model.safetensors",
                "tokenizer": BASE / "modernbert/tokenizer.json",
            }.items()
        }
        prov["style"] = style
        if dest.exists():
            if load(dest)["provenance"] != prov:
                raise ValueError("Different cached training bank")
            continue
        chunks, status, hashes = [], [], []
        for episode in range(
            cfg["train_start"], cfg["train_start"] + cfg["train_books"]
        ):
            for row in editions("train", episode, style):
                title = SERVICES[(episode // 2) % 3].capitalize() + " visitor schedule"
                x, g, off = worker.encode(row["body"], title)
                y = label_bank(row["body"], dict(enumerate(row["full"])), x, g, off)[
                    "labels"
                ][:, 0]
                if y.tolist() != [row["order"].index(f) for f in range(3)]:
                    raise ValueError("Literal fell outside its annotated sentence")
                means, _ = sentence_means(x.float()[None], g[None])
                chunks.append(means[0, y].half())
                if row["role"] == 0:
                    status.append([1 if a else 2 for a in row["active"]])
                hashes.append(hashlib.sha256(row["body"].encode()).hexdigest())
        atomic_save(
            {
                "provenance": prov,
                "means": torch.stack(chunks).reshape(cfg["train_books"], 4, 2, 3, -1),
                "status": torch.tensor(status).reshape(cfg["train_books"], 4, 3),
                "bodies": hashes,
            },
            dest,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    with (a.run / "data.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(a.run, a.device)
