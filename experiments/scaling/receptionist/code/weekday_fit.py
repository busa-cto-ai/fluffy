"""Train the weekday attention readout while preserving the other acoustic outputs."""

import argparse
import fcntl
from collections import Counter
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash

from .callers import AcousticPolicy
from .corpus import DAYS, ROOT, write_json
from .listener_review import read
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .weekday_speakers import DESIGN
from .weekday_states import load


class DayReadout(nn.Module):
    def __init__(self, parent):
        super().__init__()
        self.pool = nn.Linear(parent.pool.in_features, 1, bias=False)
        with torch.no_grad():
            self.pool.weight.copy_(parent.pool.weight[1:2])
        self.head = deepcopy(parent.heads[1])

    def forward(self, x, lengths):
        mask = torch.arange(x.size(1), device=x.device) >= lengths[:, None]
        attention = self.pool(x).squeeze(-1).masked_fill(mask, -torch.inf).softmax(-1)
        return self.head((attention[:, None] @ x).squeeze(1))

    @torch.no_grad()
    def install(self, parent):
        parent.pool.weight[1].copy_(self.pool.weight[0])
        parent.heads[1].load_state_dict(self.head.state_dict())


def data(path, device, arm=None):
    bank = load(path)
    items = [
        (r, x)
        for r, x in zip(bank["rows"], bank["states"], strict=True)
        if not arm or arm in r["arms"]
    ]
    if arm:
        items.sort(
            key=lambda v: (
                v[0]["family"],
                v[0]["site"],
                v[0]["field"],
                v[0]["day"],
                v[0]["speaker"].startswith("am_"),
            )
        )
    rows, states = zip(*items, strict=True)
    return (
        pad_sequence(states, batch_first=True).to(device),
        torch.tensor([len(x) for x in states], device=device),
        torch.tensor([r["day"] for r in rows], device=device),
        rows,
    )


@torch.no_grad()
def predict(head, bank):
    x, n, y, rows = bank
    values = torch.cat(
        [head(x[i : i + 64], n[i : i + 64]) for i in range(0, len(x), 64)]
    ).cpu()
    ids = values.argmax(-1).tolist()
    by_voice, by_condition = {}, {}
    confused = Counter()
    for row, pred in zip(rows, ids, strict=True):
        gold = row["day"]
        for bucket, key in (
            (by_voice, row["speaker"]),
            (by_condition, row.get("condition", "first_turn")),
        ):
            stats = bucket.setdefault(key, {"correct": 0, "total": 0})
            stats["total"] += 1
            stats["correct"] += gold == pred
        if pred != gold:
            confused[f"{DAYS[gold]} to {DAYS[pred]}"] += 1
    return {
        "correct": int((values.argmax(-1) == y.cpu()).sum()),
        "total": len(rows),
        "by_voice": by_voice,
        "by_condition": by_condition,
        "confusions": dict(confused),
    }, ids


def selection(metric):
    return min(v["correct"] for v in metric["by_voice"].values()), metric["correct"]


def parent_listener():
    parent = AcousticPolicy().eval()
    path = BASE / "listener.pt"
    if file_hash(path) != read(DESIGN)["listener_sha256"]:
        raise ValueError("Expected candidate 05 listener")
    parent.load_state_dict(load(path))
    return parent


def fit(run, device):
    cfg = read(DESIGN)
    cal = data(run / "calibration.pt", device)
    old = data(run / "rehearsal.pt", device)
    original = parent_listener()
    paired = None
    for arm in ("familiar", "varied"):
        training = data(run / "fit.pt", device, arm)
        scripts = [
            (r["text"], r["day"], r["speaker"].startswith("am_")) for r in training[3]
        ]
        if len(scripts) != 270 or (paired is not None and paired != scripts):
            raise ValueError("Training arms must match every question, day and draw")
        paired = scripts
        head = DayReadout(original).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.001)
        out = run / arm
        out.mkdir(exist_ok=True)
        snap = out / "last.pt"
        prov = {
            "design": file_hash(DESIGN),
            "trainer": file_hash(Path(__file__)),
            "arm": arm,
            "inputs": {
                name: file_hash(run / (name + ".pt"))
                for name in ("fit", "rehearsal", "calibration")
            },
        }
        state = {"provenance": prov, "step": 0, "history": []}
        if snap.exists():
            state = load(snap)
            if state["provenance"] != prov:
                raise ValueError("Different weekday training inputs")
            head.load_state_dict(state["head"])
            opt.load_state_dict(state["optimizer"])
        if not state["history"]:
            metric, _ = predict(head, cal)
            state.update(
                best=deepcopy(head.state_dict()),
                best_step=0,
                best_score=selection(metric),
                history=[{"step": 0, "calibration": metric}],
            )
        for step in range(state["step"] + 1, cfg["steps"] + 1):
            gen = torch.Generator().manual_seed(cfg["seed"] + step)
            opt.zero_grad(set_to_none=True)
            for bank, k in ((training, 48), (old, 16)):
                x, n, y, _ = bank
                idx = torch.randint(len(x), (k,), generator=gen).to(device)
                (F.cross_entropy(head(x[idx], n[idx]), y[idx]) * k / 64).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.param_groups[0]["lr"] = 0.0001 + 0.0009 * (1 - step / cfg["steps"])
            opt.step()
            if step % cfg["checkpoint_interval"] == 0:
                metric, _ = predict(head, cal)
                state["history"].append({"step": step, "calibration": metric})
                if selection(metric) > tuple(state["best_score"]):
                    state.update(
                        best=deepcopy(head.state_dict()),
                        best_step=step,
                        best_score=selection(metric),
                    )
                state.update(
                    step=step, head=head.state_dict(), optimizer=opt.state_dict()
                )
                atomic_save(state, snap)
        head.load_state_dict(state["best"])
        export = deepcopy(original)
        head.cpu().install(export)
        atomic_save(export.state_dict(), out / "listener.pt")
        write_json(
            out / "curve.json",
            {
                "history": state["history"],
                "selected": state["best_step"],
                "trainable": sum(p.numel() for p in head.parameters()),
            },
        )


def assess(run, device):
    original = parent_listener()
    outcomes = {}
    earlier = read(
        Path("runs/receptionist-proposal-verifier-01/input-transcripts.json")
    )
    recorded = {r["question"]: r["listener_day"] for r in earlier}
    by_part = {
        part: data(run / (part + ".pt"), device)
        for part in ("diagnostic", "fresh", "retention", "calibration")
    }
    for arm in ("parent", "familiar", "varied"):
        path = BASE / "listener.pt" if arm == "parent" else run / arm / "listener.pt"
        adapted = AcousticPolicy().eval()
        adapted.load_state_dict(load(path))
        for k, v in original.state_dict().items():
            other = adapted.state_dict()[k]
            if k == "pool.weight":
                v, other = v[[0, 2]], other[[0, 2]]
            if not k.startswith("heads.1.") and not torch.equal(v, other):
                raise ValueError("An unrelated listener parameter changed")
        head = DayReadout(adapted).to(device)
        results = {}
        for part, bank in by_part.items():
            metric, ids = predict(head, bank)
            if (
                part == "diagnostic"
                and arm == "parent"
                and any(
                    recorded[r["id"]] != DAYS[i]
                    for r, i in zip(bank[3], ids, strict=True)
                )
            ):
                raise ValueError(
                    "Frozen first-turn features failed to reproduce the prior microphone decisions"
                )
            results[part] = metric
            if part in ("diagnostic", "fresh"):
                write_json(
                    run / f"{arm}-{part}-predictions.json",
                    [
                        {"id": r["id"], "weekday": DAYS[i], "turns": r["turns"]}
                        for r, i in zip(bank[3], ids, strict=True)
                    ],
                )
        outcomes[arm] = {
            "weights": file_hash(path),
            "selected_step": 0
            if arm == "parent"
            else read(run / arm / "curve.json")["selected"],
            "scores": results,
        }
    write_json(
        ROOT / "results/weekday-speakers-listener.json",
        {
            "design": file_hash(DESIGN),
            "inputs": {k: file_hash(run / (k + ".pt")) for k in by_part},
            "arms": outcomes,
        },
    )
    print(
        {
            k: {p: r["correct"] for p, r in v["scores"].items()}
            for k, v in outcomes.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(a.run, a.device)
        assess(a.run, a.device)
