"""Cache complete source-aligned clock features and independently labeled target pairs."""

import argparse
import fcntl
import hashlib
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash

from .corpus import ROOT
from .evidence import SpanPolicy, TextWorker
from .joint_data import examples
from .joint_hours import clock_inputs
from .listener_review import read
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .service_fit import RANGE, RANGE_SHA
from .weekday_states import load

RESERVE = ROOT.parents[2] / "datasets/receptionist-v1/joint-hours-confirmation.json"
RESERVE_SHA = "987a358584baef1b2ae02bc065c5b77a2f300fc2613d9e54493b3dc9f4d366bb"


def fingerprint():
    paths = [
        ROOT / "code" / (s + ".py")
        for s in (
            "joint_data",
            "joint_hours",
            "joint_bank",
            "range_reader",
            "range_data",
            "range_scope",
            "service_pairs",
        )
    ]
    return {
        str(p): file_hash(p)
        for p in [
            *paths,
            BASE / "modernbert/model.safetensors",
            BASE / "modernbert/tokenizer.json",
            RANGE,
            RESERVE,
        ]
    }


@torch.inference_mode()
def prepare(run, device):
    sig = fingerprint()
    if sig[str(RESERVE)] != RESERVE_SHA or sig[str(RANGE)] != RANGE_SHA:
        raise ValueError("Changed starting pointer or reserved sources")
    path = run / "features.pt"
    if path.exists():
        if load(path)["provenance"] != sig:
            raise ValueError("Stale clock features")
        return
    parent = SpanPolicy.from_bundle(load(RANGE)).to(device).eval()
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    seen = {
        hashlib.sha256(r["body"].encode()).hexdigest() for r in read(RESERVE)["sources"]
    }
    banks = {}
    for split in ("train", "test"):
        vectors, ranges, prior, counts, gold, names, bodies = [], [], [], [], [], [], []
        for i, (body, targets, family) in enumerate(examples(split)):
            h = hashlib.sha256(body.encode()).hexdigest()
            if h in seen:
                raise ValueError("Different partitions share a READ")
            x, _, off = worker.encode(
                body, ("Office", "Clinic", "Library")[i % 3] + " visitor schedule"
            )
            v, rel, p, spans = clock_inputs(parent, body, off, x.float().to(device))
            y = [spans.index(g) + 1 if g else 0 for g in targets]
            vectors.append(v.cpu().half())
            ranges.append(rel.cpu().half())
            prior.append(p.cpu().float())
            counts.append(len(v))
            gold.append(y)
            names.append(family)
            bodies.append(h)
        banks[split] = {
            "x": pad_sequence(vectors, batch_first=True),
            "rel": pad_sequence(ranges, batch_first=True),
            "prior": pad_sequence(prior, batch_first=True),
            "n": torch.tensor(counts),
            "y": torch.tensor(gold).reshape(-1, 5, 2),
            "families": names,
            "bodies": bodies,
        }
        seen.update(bodies)
    atomic_save({"provenance": sig, **banks}, path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(exist_ok=True, parents=True)
    with (a.run / "bank.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(a.run, a.device)
