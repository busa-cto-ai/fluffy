"""Fit independent and paired clock selections with identical documents and optimizers."""

import argparse
import fcntl
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .corpus import ROOT, write_json
from .joint_bank import fingerprint
from .joint_hours import HoursHead, restrict
from .refine_voice import atomic_save
from .service_fit import RANGE
from .weekday_states import load

STEPS = 8000
MILESTONES = (0, 2000, 4000, 6000, 8000)


def tensors(rows, device):
    return {k: rows[k].to(device) for k in ("x", "rel", "prior", "n", "y")}


def scores(head, data, ids):
    x = data["x"][ids].float()
    mask = torch.arange(x.size(1), device=x.device)[None, :] < data["n"][ids, None]
    return head(x, data["rel"][ids].float(), data["prior"][ids], mask)


@torch.inference_mode()
def measure(head, data, names, shortlist=False):
    summary = defaultdict(Counter)
    for ids in torch.arange(len(names), device=data["x"].device).split(64):
        sc = scores(head, data, ids)
        if shortlist:
            n = data["n"][ids]
            valid = (
                torch.arange(sc.size(-1) - 1, device=ids.device)[None, :] < n[:, None]
            )
            sc = restrict(
                sc,
                data["prior"][ids].masked_fill(~valid[:, :, None, None], float("-inf")),
            )
        k = sc.flatten(-2).argmax(-1)
        guesses = torch.stack((k // sc.size(-1), k % sc.size(-1)), -1)
        true = data["y"][ids]
        hit = guesses == true
        details = torch.stack(
            (
                hit.sum((1, 2)),
                hit.all(-1).sum(1),
                hit.all(2).all(1),
                ((true > 0) & hit).sum((1, 2)),
                (true > 0).sum((1, 2)),
                ((true == 0) & (guesses > 0)).sum((1, 2)),
                (true == 0).sum((1, 2)),
            ),
            1,
        ).tolist()
        for i, v in zip(ids.tolist(), details, strict=True):
            fields = dict(
                zip(
                    (
                        "exact_fields",
                        "exact_pairs",
                        "exact_passages",
                        "supported_exact",
                        "supported",
                        "unsupported_numeric",
                        "unsupported",
                    ),
                    v,
                    strict=True,
                )
            )
            for group in ("all", names[i]):
                summary[group].update(fields, passages=1)
    return summary


def train(run, mode, seed, train_set, test_set, names, bank_sha, device):
    dest = run / f"{mode}-{seed}"
    dest.mkdir(exist_ok=True)
    cfg = {
        "mode": mode,
        "seed": seed,
        "steps": STEPS,
        "features": bank_sha,
        "fit_code": file_hash(Path(__file__)),
    }
    torch.manual_seed(seed)
    paired = mode == "joint"
    base = load(RANGE)
    head = HoursHead(base["inputs"], paired).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=0.0004, weight_decay=0.01)
    ck = dest / "last.pt"
    start = restore_checkpoint(ck, head, opt, cfg) if ck.exists() else 0
    curve = dest / "losses.json"

    history = json.loads(curve.read_text()) if curve.exists() else {}
    # Fixed batches make the optimizer exactly resumable at every checkpoint.
    for step in range(start + 1, STEPS + 1):
        ids = torch.randint(
            len(train_set["n"]),
            (32,),
            generator=torch.Generator().manual_seed(seed * 100000 + step),
        ).to(device)
        sc = scores(head, train_set, ids)
        y = train_set["y"][ids]
        label = y[..., 0] * sc.size(-1) + y[..., 1]
        per_day = F.cross_entropy(
            sc.flatten(0, 1).flatten(1), label.flatten(), reduction="none"
        ).reshape_as(label)
        has = y.any(-1)
        loss = 0.5 * (
            (per_day * has).sum() / has.sum().clamp_min(1)
            + (per_day * ~has).sum() / (~has).sum().clamp_min(1)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = 0.00004 + 0.00036 * (1 - step / STEPS)
        opt.step()
        if step % 500 == 0:
            if step in MILESTONES:
                history[str(step)] = float(loss.detach())
                write_json(curve, history)
            save_checkpoint(ck, head, opt, step, cfg)
    head.eval()
    result = {
        "provenance": cfg,
        "parameters_fit": sum(p.numel() for p in head.parameters()),
        "minibatch_loss": history,
        "test": measure(head, test_set, names),
        "reader": {},
    }
    if paired:
        result["shortlist_test"] = measure(head, test_set, names, True)
    for short in [False, True] if paired else [False]:
        folder = run / (f"limited-{seed}" if short else dest.name)
        folder.mkdir(exist_ok=True)
        path = folder / "reader.pt"
        atomic_save(
            {
                "hours_parent": base,
                "encoder": base["encoder"],
                "inputs": base["inputs"],
                "paired_hours": paired,
                "shortlist": short,
                "normalize_clock_spans": True,
                "weights": head.cpu().state_dict(),
            },
            path,
        )
        result["reader"][folder.name] = file_hash(path)
    write_json(ROOT / f"results/joint-hours-fit-{mode}-{seed}.json", result)


def main(run, device):
    cache = run / "features.pt"
    data = load(cache)
    if data["provenance"] != fingerprint():
        raise ValueError("Feature bank or source changed")
    train_set = tensors(data["train"], device)
    test_set = tensors(data["test"], device)
    names = data["test"]["families"]
    bank_sha = file_hash(cache)
    (run / "pointer").mkdir(exist_ok=True)
    atomic_save(load(RANGE), run / "pointer/reader.pt")
    torch.set_float32_matmul_precision("high")
    for seed in (37, 83):
        for mode in ("independent", "joint"):
            train(run, mode, seed, train_set, test_set, names, bank_sha, device)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(a.run, a.device)
