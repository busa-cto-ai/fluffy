"""Teach the existing attention query to read the audio frames that contain the weekday."""

import argparse
import fcntl
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash

from .corpus import DAYS, ROOT, write_json
from .listener_review import read
from .refine_voice import atomic_save
from .weekday_alignment import DESIGN
from .weekday_fit import DayReadout, data, parent_listener, predict
from .weekday_states import load


def mass_loss(head, x, lengths, bounds):
    pos = torch.arange(x.size(1), device=x.device)
    valid = pos < lengths[:, None]
    word = (pos >= bounds[:, 0, None]) & (pos < bounds[:, 1, None]) & valid
    logits = head.pool(x).squeeze(-1)
    return (
        logits.masked_fill(~valid, -torch.inf).logsumexp(-1)
        - logits.masked_fill(~word, -torch.inf).logsumexp(-1)
    ).mean()


@torch.no_grad()
def mean_mass(head, bank, bounds):
    x, n, *_ = bank
    values = []
    for start in range(0, len(n), 64):
        sl = slice(start, start + 64)
        vals = head.pool(x[sl]).squeeze(-1)
        pos = torch.arange(x.size(1), device=x.device)
        probs = vals.masked_fill(pos >= n[sl, None], -torch.inf).softmax(-1)
        values.extend(
            (probs * ((pos >= bounds[sl, 0, None]) & (pos < bounds[sl, 1, None])))
            .sum(-1)
            .cpu()
            .tolist()
        )
    return sum(values) / len(values)


def train(run, device):
    cfg = read(DESIGN)
    fit = data(run / "fit.pt", device, "varied")
    old = data(run / "rehearsal.pt", device)
    alignment = run / "training-word-times.json"
    meta = read(alignment)
    if meta["design"] != file_hash(DESIGN):
        raise ValueError("Changed teacher timing recipe")
    keyed = {r["id"]: r for r in meta["rows"]}
    spans = []
    for q, n in zip(fit[3], fit[1].tolist(), strict=True):
        row = keyed[q["id"]]
        times = row["frame_bounds"]
        if (
            row["wav"] != q["sha256"]
            or row["frames"] != n
            or (times and not 0 <= times[0] < times[1] <= n)
        ):
            raise ValueError(
                "Training frame boundaries disagree with the streaming listener"
            )
        # A pause can split a question after the spoken weekday. That example
        # keeps its original classification loss and contributes zero timing loss.
        spans.append(times if times else [0, n])
    bounds = torch.tensor(spans, device=device)
    banks = {
        p: data(run / (p + ".pt"), device)
        for p in ("diagnostic", "fresh", "retention", "calibration")
    }
    output = {}
    for arm, factor in (("matched", 0), ("localized", cfg["mass_weight"])):
        folder = run / ("localization-" + arm)
        folder.mkdir(exist_ok=True)
        origin = parent_listener()
        head = DayReadout(origin).to(device)
        visible = torch.tensor(
            [keyed[q["id"]]["frame_bounds"] is not None for q in fit[3]], device=device
        )
        audible = (fit[0][visible], fit[1][visible], fit[2][visible], None)
        start_mass = mean_mass(head, audible, bounds[visible])
        opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.001)
        snap = folder / "last.pt"
        provenance = {
            "arm": arm,
            "trainer": file_hash(Path(__file__)),
            "recipe": file_hash(DESIGN),
            "alignment": file_hash(alignment),
            "fit": file_hash(run / "fit.pt"),
            "old": file_hash(run / "rehearsal.pt"),
        }
        start = 0
        if snap.exists():
            saved = load(snap)
            if saved["provenance"] != provenance:
                raise ValueError("Incompatible localized fit checkpoint")
            head.load_state_dict(saved["head"])
            opt.load_state_dict(saved["optimizer"])
            start = saved["step"]
        for step in range(start + 1, cfg["steps"] + 1):
            gen = torch.Generator().manual_seed(cfg["seed"] + step)
            opt.zero_grad(set_to_none=True)
            for bank, k in ((fit, cfg["new_batch"]), (old, cfg["rehearsal_batch"])):
                x, n, y, _ = bank
                idx = torch.randint(len(x), (k,), generator=gen).to(device)
                loss = F.cross_entropy(head(x[idx], n[idx]), y[idx])
                if bank is fit and factor:
                    loss = loss + factor * mass_loss(head, x[idx], n[idx], bounds[idx])
                (loss * k / 64).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.param_groups[0]["lr"] = 0.0001 + 0.0009 * (1 - step / cfg["steps"])
            opt.step()
            if step % cfg["interval"] == 0:
                atomic_save(
                    {
                        "head": head.state_dict(),
                        "optimizer": opt.state_dict(),
                        "step": step,
                        "provenance": provenance,
                    },
                    snap,
                )
        end_mass = mean_mass(head, audible, bounds[visible])
        measures = {}
        for part, bank in banks.items():
            measures[part], ids = predict(head, bank)
            if part in ("fresh", "diagnostic"):
                write_json(
                    run / f"localization-{arm}-{part}-predictions.json",
                    [
                        {"id": r["id"], "weekday": DAYS[i]}
                        for r, i in zip(bank[3], ids, strict=True)
                    ],
                )
        head.cpu().install(origin)
        if arm == "matched":
            previous = load(run / "varied-final/listener.pt")
            if any(
                not torch.equal(v, previous[k]) for k, v in origin.state_dict().items()
            ):
                raise ValueError(
                    "Zero-loss control did not exactly reproduce the unaligned training run"
                )
        atomic_save(origin.state_dict(), folder / "listener.pt")
        output[arm] = {
            "weights": file_hash(folder / "listener.pt"),
            "training_attention_mass_before": start_mass,
            "training_attention_mass_after": end_mass,
            "scores": measures,
        }
    write_json(
        ROOT / "results/weekday-localization.json",
        {
            "design": file_hash(DESIGN),
            "alignment": file_hash(alignment),
            "training_recordings": len(spans),
            "weekdays_within_final_segment": int(visible.sum()),
            "minimum_envelope_correlation": min(
                r["envelope_correlation"] for r in keyed.values()
            ),
            "largest_alignment_shift_samples": max(
                abs(r["reconstruction_lag_samples"]) for r in keyed.values()
            ),
            "matched_control_exactly_reproduced": True,
            "arms": output,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", default="cuda")
    a = parser.parse_args()
    with (a.run / "localization.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(a.run, a.device)
