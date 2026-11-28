"""Train a matched opening, closing and room readout on the production listener states."""

import argparse
import fcntl
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint
from src.codec import FRAME, MimiCodec
from src.context import Pack

from .admission import verify_rows
from .corpus import FIELDS, ROOT, WORK, write_json
from .field_pairs import SPLITS, scripts
from .listener_review import read
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .session import Session
from .voice import CODEC, read_pcm
from .weekday_fit import parent_listener
from .weekday_states import load

DESIGN = ROOT / "data/field-pairs.json"


class FieldReadout(nn.Module):
    def __init__(self, parent):
        super().__init__()
        self.pool = nn.Linear(parent.pool.in_features, 1, bias=False)
        with torch.no_grad():
            self.pool.weight.copy_(parent.pool.weight[2:3])
        self.head = deepcopy(parent.heads[2])

    def forward(self, x, lengths):
        padding = torch.arange(x.size(1), device=x.device) >= lengths[:, None]
        attention = self.pool(x).squeeze(-1).masked_fill(padding, -torch.inf).softmax(1)
        return self.head((attention[:, None] @ x).squeeze(1))

    @torch.no_grad()
    def install(self, parent):
        parent.pool.weight[2].copy_(self.pool.weight[0])
        parent.heads[2].load_state_dict(self.head.state_dict())


class Capture(Session):
    def decide(self, seq):
        self.decisions.append(self.engine.listener.states(seq)[0].cpu())
        return []


@torch.inference_mode()
def extract(run, part, device):
    cfg = read(DESIGN)
    root = WORK / "callers" / SPLITS[part]
    rows = read(root / "manifest.json")
    planned = list(scripts(part))
    if [{k: r[k] for k in q} for r, q in zip(rows, planned, strict=True)] != planned:
        raise ValueError("Caller labels diverge from the designed panel")
    verify_rows(SPLITS[part], "input", rows)
    provenance = {
        "manifest": file_hash(root / "manifest.json"),
        "listener": file_hash(BASE / "listener.pt"),
        "codec": file_hash(CODEC),
        "design": file_hash(DESIGN),
        "code": file_hash(Path(__file__)),
    }
    dest = run / (part + ".pt")
    if dest.exists():
        if load(dest)["provenance"] != provenance:
            raise ValueError("Feature preparation inputs changed")
        return
    engine = SimpleNamespace(
        input=MimiCodec(device, weights=CODEC),
        device=device,
        listener=parent_listener().to(device),
    )
    states, counts = [], []
    for row in rows:
        pcm = read_pcm(root / row["wav"])
        frames = np.pad(pcm, (0, -len(pcm) % FRAME + 6 * FRAME)).reshape(-1, FRAME)
        session = Capture(
            engine,
            Pack({"scope": "training", "documents": []}),
            endpoint_grace_ticks=cfg["endpoint_grace_ticks"],
        )
        session.decisions = []
        try:
            for frame in frames:
                session.step(frame)
        finally:
            session.close()
        if not session.decisions:
            raise ValueError(f"No audible completed turn in {row['id']}")
        counts.append(len(session.decisions))
        states.append(session.decisions[-1])
    atomic_save(
        {"rows": rows, "states": states, "counts": counts, "provenance": provenance},
        dest,
    )


def batch(bank, device, indices=None):
    indices = range(len(bank["rows"])) if indices is None else indices
    states = [bank["states"][i] for i in indices]
    return (
        pad_sequence(states, batch_first=True).to(device),
        torch.tensor([len(h) for h in states], device=device),
        torch.tensor([bank["rows"][i]["field"] for i in indices], device=device),
    )


@torch.inference_mode()
def score(head, bank):
    x, lengths, labels = bank
    pred = torch.cat(
        [
            head(z, n).argmax(1)
            for z, n in zip(x.split(64), lengths.split(64), strict=True)
        ]
    )
    return {
        field: {
            "correct": int(((pred == labels) & (labels == i)).sum()),
            "total": int((labels == i).sum()),
        }
        for i, field in enumerate(FIELDS)
    }


def fit(run, device):
    cfg = read(DESIGN)
    prior = Path(cfg["prior_states"])
    for name in ("rehearsal", "retention"):
        if file_hash(prior / (name + ".pt")) != cfg[name + "_sha256"]:
            raise ValueError("Changed control or rehearsal data")
    old, controls = (
        load(prior / (name + ".pt")) for name in ("rehearsal", "retention")
    )
    if {r["split"] for r in old["rows"]} != {"train", "train-extra"}:
        raise ValueError("Rehearsal inputs must be training-only")
    rehearsal, retention = batch(old, device), batch(controls, device)
    fits = [load(run / (arm + ".pt")) for arm in cfg["arms"]]
    kept = []
    for i, (left, right) in enumerate(zip(*(b["rows"] for b in fits), strict=True)):
        if any(
            left[k] != right[k] for k in ("site", "day", "field", "speaker", "family")
        ):
            raise ValueError("Fitting arms are unmatched")
        if all(b["counts"][i] == 1 for b in fits):
            kept.append(i)
    original = parent_listener()
    outcomes = {
        "parent": {"retention": score(FieldReadout(original).to(device), retention)}
    }
    for arm, source in zip(cfg["arms"], fits, strict=True):
        fresh = batch(source, device, kept)
        folder = run / arm
        folder.mkdir(exist_ok=True)
        checkpoint = folder / "last.pt"
        head = FieldReadout(original).to(device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.001)
        provenance = {
            "design": file_hash(DESIGN),
            "code": file_hash(Path(__file__)),
            "arm": arm,
            "training_states": {a: file_hash(run / (a + ".pt")) for a in cfg["arms"]},
        }
        step = (
            restore_checkpoint(checkpoint, head, optimizer, provenance)
            if checkpoint.exists()
            else 0
        )
        first_update = step + 1
        for step in range(first_update, cfg["steps"] + 1):
            gen = torch.Generator().manual_seed(cfg["seed"] + step)
            optimizer.zero_grad(set_to_none=True)
            for (x, lengths, labels), k in ((fresh, 40), (rehearsal, 24)):
                take = torch.randint(len(labels), (k,), generator=gen).to(device)
                (
                    F.cross_entropy(head(x[take], lengths[take]), labels[take]) * k / 64
                ).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1)
            optimizer.param_groups[0]["lr"] = 0.0001 + 0.0009 * (
                1 - step / cfg["steps"]
            )
            optimizer.step()
            if step % cfg["checkpoint_interval"] == 0:
                save_checkpoint(checkpoint, head, optimizer, step, provenance)
        outcomes[arm] = {
            "updates": step,
            "fit": score(head, fresh),
            "retention": score(head, retention),
            "trainable": sum(p.numel() for p in head.parameters()),
            "kept": len(kept),
            "paired_recordings": len(source["rows"]),
            "rehearsal": len(old["rows"]),
            "checkpoint": file_hash(checkpoint),
            "provenance": provenance,
        }
        export = deepcopy(original)
        head.cpu().install(export)
        atomic_save(export.state_dict(), folder / "listener.pt")
        exported = load(folder / "listener.pt")
        for k, v in original.state_dict().items():
            other = exported[k]
            if k == "pool.weight":
                v, other = v[:2], other[:2]
            if not k.startswith("heads.2.") and not torch.equal(v, other):
                raise ValueError("Export changed an unrelated parameter")
        outcomes[arm]["listener"] = file_hash(folder / "listener.pt")
    write_json(ROOT / "results/field-pairs-training.json", outcomes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("action", choices=("short", "long", "fit"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(exist_ok=True, parents=True)
    with (a.run / (a.action + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if a.action == "fit":
            fit(a.run, a.device)
        else:
            extract(a.run, a.action, a.device)
