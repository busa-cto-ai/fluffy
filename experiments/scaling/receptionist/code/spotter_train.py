"""Fit a weekday spotter using utterance labels, with optional training word boundaries."""

import argparse
import fcntl
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash

from .callers import WeekdaySpotter
from .corpus import write_json
from .listener_review import read
from .refine_voice import atomic_save
from .spotter_features import DESIGN
from .weekday_alignment import DESIGN as TIMING_DESIGN
from .weekday_fit import data, parent_listener
from .weekday_states import load


def time_loss(frames, days, bounds):
    """Reward temporal evidence for the correct day inside its measured interval."""
    actual = frames.gather(
        2, days[:, None, None].expand(-1, frames.size(1), 1)
    ).squeeze(2)
    t = torch.arange(frames.size(1), device=frames.device)
    inside = (t >= bounds[:, 0, None]) & (t < bounds[:, 1, None])
    return (
        actual.logsumexp(1) - actual.masked_fill(~inside, -torch.inf).logsumexp(1)
    ).mean()


def train(run, device):
    cfg = read(DESIGN)
    timing_path = Path(cfg["prior_run"]) / "training-word-times.json"
    alignment = read(timing_path)
    if alignment["design"] != file_hash(TIMING_DESIGN):
        raise ValueError("Training word timing protocol changed")
    training = data(run / "fit.pt", device)
    old = data(run / "rehearsal.pt", device)
    keyed = {r["id"]: r for r in alignment["rows"]}
    bounds = []
    for q, n in zip(training[3], training[1].tolist(), strict=True):
        row = keyed[q["id"]]
        if (
            row["frames"] != n
            or row["wav"] != q["sha256"]
            or q["split"] != "train-weekday"
        ):
            raise ValueError("Timing belongs to a different training example")
        bounds.append(row["frame_bounds"] or [0, n])
    bounds = torch.tensor(bounds, device=device)
    if any(r["split"] not in ("train", "train-extra") for r in old[3]):
        raise ValueError("Rehearsal requires training-only recordings")
    for arm in cfg["arms"]:
        torch.manual_seed(cfg["seed"])
        head = WeekdaySpotter(training[0].size(-1)).to(device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=0.0005, weight_decay=0.01)
        folder = run / arm
        folder.mkdir(exist_ok=True)
        checkpoint = folder / "last.pt"
        provenance = {
            k: file_hash(p)
            for k, p in {
                "recipe": DESIGN,
                "trainer": Path(__file__),
                "network": Path(__file__).with_name("callers.py"),
                "fit": run / "fit.pt",
                "rehearsal": run / "rehearsal.pt",
                "timing": timing_path,
            }.items()
        }
        provenance["arm"] = arm
        step = 0
        curve = []
        if checkpoint.exists():
            saved = load(checkpoint)
            if saved["provenance"] != provenance:
                raise ValueError("Incompatible spotter checkpoint")
            step = saved["step"]
            head.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            curve = saved["curve"]
        first_step = step + 1
        for step in range(first_step, cfg["steps"] + 1):
            gen = torch.Generator().manual_seed(cfg["seed"] + step)
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for bank, k in ((training, 24), (old, 40)):
                x, n, y, _ = bank
                idx = torch.randint(len(x), (k,), generator=gen).to(device)
                frames = head.frames(x[idx], n[idx])
                loss = F.cross_entropy(frames.logsumexp(1), y[idx])
                losses.append(loss.detach())
                if bank is training and arm == "word_timed":
                    loss = loss + cfg["timing_weight"] * time_loss(
                        frames, y[idx], bounds[idx]
                    )
                (loss * k / 64).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1)
            optimizer.param_groups[0]["lr"] = 0.00005 + 0.00045 * (
                1 - step / cfg["steps"]
            )
            optimizer.step()
            if step % cfg["checkpoint_interval"] == 0:
                curve.append(
                    {
                        "step": step,
                        "fit_batch_ce": float(losses[0]),
                        "rehearsal_batch_ce": float(losses[1]),
                    }
                )
                atomic_save(
                    {
                        "step": step,
                        "model": head.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "curve": curve,
                        "provenance": provenance,
                    },
                    checkpoint,
                )
        model = parent_listener()
        model.weekday_spotter = head.cpu()
        atomic_save(model.state_dict(), folder / "listener.pt")
        write_json(
            folder / "curve.json",
            {
                "history": curve,
                "step": step,
                "trainable": sum(p.numel() for p in head.parameters()),
                "provenance": provenance,
            },
        )
        print(arm, curve[-1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        train(a.run, a.device)
