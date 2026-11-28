"""Separate effects of extra steps, conversational wording and real acoustic word supervision."""

import argparse
import fcntl
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .callers import AcousticPolicy, HoursReadout
from .corpus import ROOT, write_json
from .field_fit import batch
from .hours_data import BOTH
from .listener_review import read
from .refine_voice import atomic_save
from .weekday_states import load

OLD = Path("runs/receptionist-human-hours-01")
REHEARSAL = Path("runs/receptionist-weekday-speakers-01/rehearsal.pt")
ARMS = ("continued", "wording", "lexical")
STEPS = 6000


def pool(ds, positive, device, *, lexical=False):
    return batch(
        ds,
        device,
        [
            i
            for i, r in enumerate(ds["rows"])
            if ((r["field"] == 1 if lexical else r["field"] == BOTH) == positive)
        ],
    )


def sample(group, size, rng):
    x, n, y = group
    ix = torch.randint(len(n), (size,), generator=rng).to(x.device)
    return x[ix], n[ix], y[ix]


def fit(run, device):
    old_data = load(OLD / "training-states.pt")
    paper = read(ROOT / "results/human-hours-training.json")
    if (
        file_hash(OLD / "listener.pt") != paper["listener"]
        or file_hash(OLD / "training-states.pt") != paper["provenance"]["features"]
        or file_hash(REHEARSAL) != paper["provenance"]["rehearsal"]
    ):
        raise ValueError("Previous listener or rehearsal source changed")
    library = load(run / "lexical-states.pt")
    fresh = load(run / "fit-states.pt")
    if {r["split"] for r in fresh["rows"]} != {"train-telephone-hours"} or {
        r["split"] for r in library["rows"]
    } != {"train-lexical"}:
        raise ValueError("A development recording entered training")
    old = [pool(old_data, k, device) for k in (True, False)]
    new = [pool(fresh, k, device) for k in (True, False)]
    word = [pool(library, k, device, lexical=True) for k in (True, False)]
    replay = batch(load(REHEARSAL), device)
    result = {}
    for arm in ARMS:
        torch.manual_seed(8123)
        model = AcousticPolicy.from_weights(load(OLD / "listener.pt"))
        gate = model.hours
        auxiliary = HoursReadout(gate.pool.in_features)
        auxiliary.pool = gate.pool
        auxiliary.classifier[0] = gate.classifier[0]
        heads = nn.ModuleDict({"intent": gate, "word": auxiliary}).to(device)
        opt = torch.optim.AdamW(heads.parameters(), lr=0.00045, weight_decay=0.001)
        prov = {
            k: file_hash(p)
            for k, p in {
                "parent": OLD / "listener.pt",
                "old": OLD / "training-states.pt",
                "rehearsal": REHEARSAL,
                "wording": run / "fit-states.pt",
                "lexical": run / "lexical-states.pt",
                "trainer": Path(__file__),
            }.items()
        }
        prov.update(arm=arm, steps=STEPS, seed=8123)
        folder = run / arm
        folder.mkdir(exist_ok=True)
        ck = folder / "last.pt"
        start = restore_checkpoint(ck, heads, opt, prov) if ck.exists() else 0
        for step in range(start + 1, STEPS + 1):
            rng = torch.Generator().manual_seed(8123 + step)
            opt.zero_grad(set_to_none=True)
            inputs = old + (old if arm == "continued" else new) + [replay]
            for group, size in zip(inputs, (10, 10, 17, 17, 10), strict=True):
                x, n, y = sample(group, size, rng)
                (
                    F.binary_cross_entropy_with_logits(
                        gate(x, n).flatten(), (y == BOTH).float()
                    )
                    * (size / 64)
                ).backward()
            if arm == "lexical":
                for group in word:
                    x, n, y = sample(group, 20, rng)
                    (
                        F.binary_cross_entropy_with_logits(
                            auxiliary(x, n).flatten(), y.float()
                        )
                        * 0.2
                    ).backward()
            torch.nn.utils.clip_grad_norm_(
                heads.parameters(), 1, error_if_nonfinite=True
            )
            opt.param_groups[0]["lr"] = 0.000045 + 0.000405 * (1 - step / STEPS)
            opt.step()
            if step % 500 == 0:
                save_checkpoint(ck, heads, opt, step, prov)
        weights = model.cpu().state_dict()
        src = load(OLD / "listener.pt")
        if any(
            not v.equal(weights[k])
            for k, v in src.items()
            if not k.startswith("hours.")
        ):
            raise ValueError("Base listener changed")
        path = folder / "listener.pt"
        if path.exists():
            saved = load(path)
            if saved.keys() != weights.keys() or any(
                not v.equal(saved[k]) for k, v in weights.items()
            ):
                raise ValueError("Existing listener export differs")
        else:
            atomic_save(weights, path)
        result[arm] = {
            "step": STEPS,
            "checkpoint": file_hash(ck),
            "listener": file_hash(path),
            "provenance": prov,
        }
    write_json(ROOT / "results/telephone-listener-training.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(a.run, a.device)
