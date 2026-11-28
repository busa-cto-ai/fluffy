"""Encode whole sentences from matched plain and compositional authority handbooks."""

import argparse
import fcntl
import hashlib
import random
from functools import cache
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash

from .clock_roles_data import editions, inventory_for
from .clock_roles_pooling import boundaries
from .corpus import ROOT, SERVICES
from .default_rule_fit import REHEARSAL
from .evidence import TextWorker
from .field_binding_data import PRIOR
from .instruction_scope import PREVIOUS
from .listener_review import read
from .reasoning_data import BASE
from .recorded_fields import READER
from .refine_voice import atomic_save
from .weekday_states import load

DESIGN = ROOT / "data/authority-attention.json"
CLOCK_RUN = Path("runs/receptionist-clock-roles-01")
START = CLOCK_RUN / "broad-cross/reader.pt"


@cache
def design():
    return read(DESIGN)


def notices(split, book, corpus):
    if corpus not in ("plain", "composed") or split not in ("train", "development"):
        raise ValueError("Unknown notice condition")
    base = next(editions(split, book, "broad" if split == "train" else "fresh"))
    ordinary, _ = inventory_for("broad" if split == "train" else "fresh")
    families = design()[split + "_decisions"]
    rng = random.Random(f"authority-questions/{split}/{book}")
    choices = [rng.choice(families) for _ in range(3)]
    # Sample two different ordinary families, so every condition presents four different notices.
    plain = [rng.sample(ordinary, 2) for _ in range(3)]
    initial = [rng.randrange(2) for _ in range(3)]
    active = [rng.randrange(2) == 1 for _ in range(3)]
    target = book % 3
    source = base["body"]
    regions = list(boundaries(source))
    for direction in range(2):
        for status in (True, False):
            active[target] = status
            initial[target] = direction
            chunks = []
            last = 0
            for f, region in zip(base["order"], regions, strict=True):
                a, b = region["notice"]
                table = choices[f] if corpus == "composed" else plain[f]
                chunks.extend((source[last:a], table[initial[f]][int(not active[f])]))
                last = b
            body = "".join(chunks) + source[last:]
            spans = []
            for enabled, s in zip(active, base["full"], strict=True):
                v = s["value"]
                if body.count(v) != 1:
                    raise ValueError("Ambiguous handbook literal")
                pos = body.index(v)
                spans.append(
                    {"value": v, "span": [pos, pos + len(v)]} if enabled else None
                )
            yield {
                "book": book,
                "body": body,
                "order": base["order"],
                "target": target,
                "direction": direction,
                "current": list(active),
                "gold": spans,
            }


def samples_from_cache():
    rows = load(READER.parents[1] / "authority-fit.pt")["rows"]
    rng = random.Random(44812)
    samples = []
    # Field-binding rows include the sentence order for every edition, including withdrawals.
    labeled = [row for row in rows if "order" in row]
    for row in rng.sample(labeled, 768):
        for j, f in enumerate(row["order"]):
            samples.append((row["x"][row["g"] == j], 1 if row["spans"][f] else 2))
    if not samples:
        raise ValueError("No admitted prior notices")
    background = []
    for path in background_sources():
        rows = load(path)["rows"]
        for row in rng.sample(rows, min(128, len(rows))):
            for j in row["g"].unique().tolist():
                if j >= 0:
                    background.append((row["x"][row["g"] == j], 0))
    return samples, background


def background_sources():
    return (
        PRIOR / "fit.pt",
        PREVIOUS / "ordinary-fit.pt",
        PREVIOUS / "transfer/fit.pt",
        REHEARSAL / "fit.pt",
    )


def pack(samples):
    seq, roles = zip(*samples, strict=True)
    return {
        "x": pad_sequence(seq, batch_first=True).half(),
        "lengths": torch.tensor([len(x) for x in seq]),
        "y": torch.tensor(roles),
    }


def prepare(run, device):
    cfg = design()
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    prov = {
        k: file_hash(p)
        for k, p in {
            "design": DESIGN,
            "code": Path(__file__),
            "encoder": BASE / "modernbert/model.safetensors",
            "tokenizer": BASE / "modernbert/tokenizer.json",
            "clock_generator": ROOT / "code/clock_roles_data.py",
            "clock_vocab": ROOT / "data/clock-roles.json",
            "older_notices": READER.parents[1] / "authority-fit.pt",
            **{f"background_{i}": p for i, p in enumerate(background_sources())},
        }.items()
    }
    for corpus in ("rehearsal", "plain", "composed"):
        dest = run / (corpus + ".pt")
        if dest.exists():
            if load(dest)["provenance"] != prov:
                raise ValueError("Different cached corpus")
            continue
        if corpus == "rehearsal":
            old, bg = samples_from_cache()
            payload = {"old": pack(old), "background": pack(bg)}
        else:
            samples, hashes = [], []
            for i in range(cfg["train_books"]):
                book = cfg["train_start"] + i
                for r in notices("train", book, corpus):
                    body = r["body"]
                    x, g, off = worker.encode(
                        body, SERVICES[(i // 3) % 3].capitalize() + " visitor schedule"
                    )
                    for j, f in enumerate(r["order"]):
                        if not (g == j).any():
                            raise ValueError("Missing source sentence")
                        s = r["gold"][f]
                        if s and not any(
                            a <= s["span"][0] < b and int(g[k]) == j
                            for k, (a, b) in enumerate(off)
                        ):
                            raise ValueError("Value is outside its labeled sentence")
                    # Sample changing target and two unchanged fields in a consistent per-book order.
                    for f in [
                        r["target"],
                        (r["target"] + 1) % 3,
                        (r["target"] + 2) % 3,
                    ]:
                        samples.append(
                            (x[g == r["order"].index(f)], 1 if r["current"][f] else 2)
                        )
                    hashes.append(hashlib.sha256(body.encode()).hexdigest())
            payload = pack(samples) | {"bodies": hashes}
        atomic_save(payload | {"provenance": prov}, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    with (a.run / "data.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(a.run, a.device)
