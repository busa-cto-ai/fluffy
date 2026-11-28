"""Encode generated English notice pairs for field and withdrawal supervision."""

import argparse
import fcntl
import hashlib
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import ROOT, SERVICES, partition
from .evidence import TextWorker, label_bank
from .field_binding_data import CONFIG, editions
from .listener_review import read
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .scope_reader import sentence_means
from .telephone_views_reader import flip
from .weekday_states import load

DESIGN = ROOT / "data/authority-placement.json"


def books(panel, start, count):
    design, cfg = read(DESIGN), read(CONFIG)
    for i in range(start, start + count):
        part = panel
        vocabulary = cfg
        if panel == "train" and i % 2:
            vocabulary = cfg | {
                "status": design["additional_train_status"],
                "fields": design["additional_train_fields"],
            }
        if panel == "reserved":
            part = "novel"
            vocabulary = cfg | {
                "novel_status": design["reserved_status"],
                "novel_fields": design["reserved_fields"],
            }
        for row in editions(part, i, vocabulary):
            if any(
                partition(v) != ("train" if part == "train" else "development")
                for v in row["values"]
            ):
                raise ValueError("Wrong value split")
            yield row


def layouts(row):
    lines = row["body"].removesuffix(".").split(". ")
    if len(lines) != 3 or [flip(flip(s)) for s in lines] != lines:
        raise ValueError("Noninvertible placement pair")
    for layout, body in (
        ("original", row["body"]),
        ("moved", ". ".join(map(flip, lines)) + "."),
    ):
        spans = []
        for value in row["values"]:
            if body.count(value) != 1:
                raise ValueError("Ambiguous literal")
            a = body.index(value)
            spans.append({"span": [a, a + len(value)], "value": value})
        yield layout, body, spans


def prepare(run, device):
    cfg = read(DESIGN)
    dest = run / "notice-means.pt"
    prov = {
        "protocol": file_hash(DESIGN),
        "vocabulary": file_hash(CONFIG),
        "generator": file_hash(Path(__file__)),
        "template": file_hash(ROOT / "code/field_binding_data.py"),
        "encoder": file_hash(BASE / "modernbert/model.safetensors"),
        "tokenizer": file_hash(BASE / "modernbert/tokenizer.json"),
    }
    if dest.exists():
        if load(dest)["provenance"] != prov:
            raise ValueError("Training bank provenance changed")
        return
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    pairs, roles, hashes = [], [], []
    for row in books("train", cfg["training_start"], cfg["training_books"]):
        pair = []
        for _, body, spans in layouts(row):
            title = SERVICES[row["episode"] % 3].capitalize() + " visitor schedule"
            x, g, offsets = worker.encode(body, title)
            label = label_bank(body, dict(enumerate(spans)), x, g, offsets)["labels"][
                :, 0
            ]
            if label.tolist() != [row["order"].index(f) for f in range(3)]:
                raise ValueError("Field value and sentence disagree")
            means, _ = sentence_means(x.float()[None], g[None])
            pair.append(means[0, label].half())
            hashes.append(hashlib.sha256(body.encode()).hexdigest())
        pairs.append(torch.stack(pair, 1))  # field, layout, input
        roles.extend(1 if flag else 2 for flag in row["current"])
    atomic_save(
        {
            "provenance": prov,
            "means": torch.cat(pairs),
            "status": torch.tensor(roles),
            "bodies": hashes,
        },
        dest,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    args.run.mkdir(exist_ok=True, parents=True)
    with (args.run / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(args.run, args.device)
