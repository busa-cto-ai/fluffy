"""Resume matched action heads, with and without the established single-field training inventory."""

import argparse
import fcntl
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .callers import HoursReadout
from .corpus import ROOT, WORK, write_json
from .dispatch_fit import subset
from .listener_review import read
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN
from .refine_voice import atomic_save
from .telephone_fit import OLD, REHEARSAL
from .weekday_states import load

LONG = Path("runs/receptionist-field-pairs-01/long.pt")
ARMS = ("continued", "rehearsed")


def train(run, device):
    training = read(ROOT / "results/recorded-fields-action-training.json")["telephone"]
    parent = run / "action/telephone/gate.pt"
    if file_hash(parent) != training["weights"]:
        raise ValueError("Action parent changed")
    weights = load(parent)
    paths = [
        PARENT_RUN / "fit-states.pt",
        OLD / "training-states.pt",
        PARENT_RUN / "lexical-states.pt",
        run / "action-negatives.pt",
    ]
    if [file_hash(p) for p in paths] != [
        training["provenance"][k] for k in ("new", "old", "narration", "controls")
    ]:
        raise ValueError("Previous action data differs")
    banks = [load(p) for p in paths]
    pools = [subset(d, lambda r: True, device) for d in banks[:3]]
    pools.extend(
        subset(banks[3], lambda r, k=k: r["kind"] == k, device)
        for k in ("scripted", "telephone")
    )
    actual = load(LONG)
    older = load(REHEARSAL)
    base = file_hash(BASE / "listener.pt")
    if (
        actual["provenance"]["listener"] != base
        or actual["provenance"]["manifest"]
        != file_hash(WORK / "callers/train-field-long/manifest.json")
        or older["provenance"]["parent"] != base
        or file_hash(REHEARSAL)
        != read(ROOT / "results/human-hours-training.json")["provenance"]["rehearsal"]
        or {r["split"] for r in actual["rows"]} != {"train-field-long"}
        or {r["split"] for r in older["rows"]} != {"train", "train-extra"}
    ):
        raise ValueError("Unmatched single-field training inventory")
    pools.extend(subset(d, lambda r: True, device) for d in (actual, older))
    summary = {}
    for arm in ARMS:
        model = HoursReadout(192).to(device)
        model.load_state_dict(weights["model"])
        opt = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.001)
        folder = run / "action" / arm
        folder.mkdir(exist_ok=True)
        prov = {
            "parent": file_hash(parent),
            "long": file_hash(LONG),
            "broad": file_hash(REHEARSAL),
            "trainer": file_hash(Path(__file__)),
            "previous": training["provenance"],
            "arm": arm,
            "steps": 6000,
            "seed": 5179,
        }
        ck = folder / "last.pt"
        step0 = restore_checkpoint(ck, model, opt, prov) if ck.exists() else 0
        batches = [
            (0, 10, 1),
            (1, 6, 1),
            (5 if arm == "rehearsed" else 0, 8, 1),
            (6 if arm == "rehearsed" else 1, 8, 1),
            (2, 8, 0),
            (3, 16, 0),
            (4, 8, 0),
        ]
        for step in range(step0 + 1, 6001):
            rng = torch.Generator().manual_seed(5179 + step)
            opt.zero_grad(set_to_none=True)
            for idx, size, y in batches:
                x, n = pools[idx][0]
                ix = torch.randint(len(n), (size,), generator=rng).to(device)
                logits = model(x[ix], n[ix]).flatten()
                (
                    F.binary_cross_entropy_with_logits(
                        logits, torch.full_like(logits, float(y))
                    )
                    * size
                    / 64
                ).backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1, error_if_nonfinite=True
            )
            opt.param_groups[0]["lr"] = 0.00003 + 0.00027 * (1 - step / 6000)
            opt.step()
            if step % 500 == 0:
                save_checkpoint(ck, model, opt, step, prov)
        with torch.inference_mode():
            cal = [
                torch.cat(
                    [
                        model(z, l).flatten().cpu()
                        for z, l in zip(x.split(32), n.split(32), strict=True)
                    ]
                )
                for _, (x, n) in pools
            ]
            # Both continuations use the same original calibration population as the parent.
            cutoff = min(0.0, float(torch.quantile(torch.cat(cal[:2]), 0.05)))
        out = folder / "gate.pt"
        export = {
            "model": model.cpu().state_dict(),
            "threshold": cutoff,
            "listener": weights["listener"],
        }
        if out.exists():
            current = load(out)
            if (
                current["threshold"] != cutoff
                or current["listener"] != weights["listener"]
                or any(
                    not current["model"][k].equal(t) for k, t in export["model"].items()
                )
            ):
                raise ValueError("Existing continuation differs")
        else:
            atomic_save(export, out)
        summary[arm] = {
            "provenance": prov,
            "weights": file_hash(out),
            "checkpoint": file_hash(ck),
            "threshold": cutoff,
            "calibration": [
                {
                    "accepted": int((v >= cutoff).sum()),
                    "available": len(v),
                    "fit": len(pools[i][0][1]),
                }
                for i, v in enumerate(cal)
            ],
        }
    write_json(ROOT / "results/recorded-fields-action-rehearsal.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "rehearsal-training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        train(a.run, a.device)
