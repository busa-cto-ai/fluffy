"""Fit a clock-occurrence pointer on generated schedules and rehearse the handbook route."""

import argparse
import fcntl
import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .corpus import ROOT, write_json
from .evidence import SpanPolicy, TextWorker
from .listener_review import read
from .range_data import SIZES, example, legacy
from .range_reader import RangeHead, features
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .weekday_states import load

PARENT = Path("runs/receptionist-mixed-notices-01/mixed-37/reader.pt")
CONFIRM = ROOT.parents[2] / "datasets/receptionist-v1/service-notices-confirmation.json"
STEPS = 10000
SEED = 37


def sources():
    return {
        p.name: file_hash(p)
        for p in (
            Path(__file__),
            ROOT / "code/range_data.py",
            ROOT / "code/range_reader.py",
            BASE / "modernbert/model.safetensors",
            BASE / "modernbert/tokenizer.json",
        )
    }


def prepare(run, device):
    dest = run / "training.pt"
    sign = sources()
    if dest.exists():
        if load(dest)["sources"] != sign:
            raise ValueError("Training inputs changed")
        return
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    vectors, means, targets, lengths, gate, bodies = [], [], [], [], [], []
    for i in range(SIZES["train"] + 384):
        positive = i < SIZES["train"]
        row = (
            example("train", i)
            if positive
            else {"body": legacy("train", i), "title": "Visitor schedule"}
        )
        x, _, off = worker.encode(row["body"], row["title"])
        v, spans = features(row["body"], off, x.float())
        y = (
            [spans.index(s) + 1 if s else 0 for s in row["gold"]]
            if positive
            else [-100] * 10
        )
        vectors.append(v.half())
        means.append(x.float().mean(0))
        lengths.append(len(v))
        targets.append(y)
        gate.append(positive)
        bodies.append(hashlib.sha256(row["body"].encode()).hexdigest())
    atomic_save(
        {
            "sources": sign,
            "x": pad_sequence(vectors, batch_first=True),
            "g": torch.stack(means),
            "y": torch.tensor(targets),
            "n": torch.tensor(lengths),
            "route": torch.tensor(gate),
            "bodies": bodies,
        },
        dest,
    )


def fit(run, device):
    cache = run / "training.pt"
    data = load(cache)
    if data["sources"] != sources():
        raise ValueError("Stale training bank")
    parent = load(PARENT)
    if (
        file_hash(PARENT)
        != read(ROOT / "results/mixed-notices-fit-mixed-37.json")["reader"]
    ):
        raise ValueError("Starting reader changed")
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    head = RangeHead(parent["inputs"]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=0.00035, weight_decay=0.01)
    cfg = {
        "seed": SEED,
        "steps": STEPS,
        "parent": file_hash(PARENT),
        "bank": file_hash(cache),
        "confirmation": file_hash(CONFIRM),
        "sources": sources(),
    }
    ck = run / "last.pt"
    start = restore_checkpoint(ck, head, opt, cfg) if ck.exists() else 0
    x, g, y, n, route = [data[k].to(device) for k in ("x", "g", "y", "n", "route")]
    positions = torch.arange(x.size(1), device=device)[None, :]
    for step in range(start + 1, STEPS + 1):
        rng = torch.Generator().manual_seed(step + SEED * 100000)
        ids = torch.cat(
            (
                torch.randint(SIZES["train"], (24,), generator=rng),
                SIZES["train"] + torch.randint(384, (8,), generator=rng),
            )
        ).to(device)
        scores = head(x[ids].float()).masked_fill(
            (positions >= n[ids, None])[..., None], -1e4
        )
        logits = F.pad(scores, (0, 0, 1, 0))
        loss = F.cross_entropy(logits, y[ids]) + F.binary_cross_entropy_with_logits(
            head.gate(g[ids]).flatten(), route[ids].float()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = 0.000035 + 0.000315 * (1 - step / STEPS)
        opt.step()
        if step % 500 == 0:
            save_checkpoint(ck, head, opt, step, cfg)
    head.cpu().eval()
    # Both baseline and challenger use the identical whole-clock surface normalization.
    variants = {
        "normalized": parent | {"normalize_clock_spans": True},
        "ranges": {
            "range_parent": parent,
            "encoder": parent["encoder"],
            "inputs": parent["inputs"],
            "weights": head.state_dict(),
            "normalize_clock_spans": True,
        },
    }
    result = {}
    for name, bundle in variants.items():
        p = run / name / "reader.pt"
        p.parent.mkdir(exist_ok=True)
        if not p.exists():
            atomic_save(bundle, p)
        saved = SpanPolicy.from_bundle(load(p)).state_dict()
        expect = SpanPolicy.from_bundle(bundle).state_dict()
        if saved.keys() != expect.keys() or any(
            not torch.equal(saved[k], v) for k, v in expect.items()
        ):
            raise ValueError("Export mismatch")
        result[name] = file_hash(p)
    write_json(
        ROOT / "results/clock-range-fit.json",
        {
            "conditions": cfg,
            "readers": result,
            "trainable": sum(p.numel() for p in head.parameters()),
            "completed": load(ck)["step"],
            "schedules": SIZES["train"],
            "handbook_negatives": 384,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    with (a.run / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(a.run, a.device)
        fit(a.run, a.device)
