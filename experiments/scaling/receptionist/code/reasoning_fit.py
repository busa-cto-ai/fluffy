"""Fit a sentence reasoner and select a checkpoint on independent calibration handbooks."""

import argparse
import fcntl
import json
import math
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .corpus import write_json
from .evidence import SpanPolicy, collate
from .reader_rehearsal import REHEARSAL
from .reasoning_data import BASE, DESIGN
from .rule_reader import RuleReader


def rate(row):
    return (
        row["supported_exact"] / row["supported"] + row["missing_null"] / row["missing"]
    ) / 2


@torch.inference_mode()
def score(model, rows, device):
    model.eval()
    tally = torch.zeros(4, dtype=torch.long, device=device)
    for i in range(0, len(rows), 8):
        x, g, labels, day, field = collate(rows[i : i + 8], device)
        sent, start, end = model(model.publish(x, g), day, field)
        selected = sent.argmax(-1) - 1
        same = g[:, None] == selected[:, :, None]
        left = start.masked_fill(~same, -1e4).argmax(-1)
        pos = torch.arange(x.size(1), device=device)
        right = end.masked_fill(
            ~(same & (pos >= left[:, :, None]) & (pos <= left[:, :, None] + 9)), -1e4
        ).argmax(-1)
        supported = labels[:, :, 0] >= 0
        exact = (
            (selected == labels[:, :, 0])
            & (left == labels[:, :, 1])
            & (right == labels[:, :, 2])
        )
        tally += torch.stack(
            (
                (exact & supported).sum(),
                supported.sum(),
                ((selected < 0) & ~supported).sum(),
                (~supported).sum(),
            )
        )
    return dict(
        zip(
            ("supported_exact", "supported", "missing_null", "missing"),
            tally.tolist(),
            strict=True,
        )
    )


def fit(run, device, source_banks=None):
    cfg = json.loads(DESIGN.read_text())["fit"]
    banks = {}
    fingerprints = {}
    for part in ("fit", "calibration"):
        path = (source_banks or run / "banks") / (part + ".pt")
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        if (
            bundle["provenance"]["design"] != file_hash(DESIGN)
            or bundle["provenance"]["part"] != part
        ):
            raise ValueError(
                "Training and calibration require independent, registered handbooks"
            )
        banks[part] = bundle["rows"]
        fingerprints[part] = file_hash(path)
    rehearsal_pools = {}
    retention = {}
    if source_banks:
        for part in ("fit", "calibration"):
            path = run / "rehearsal-banks" / (part + ".pt")
            data = torch.load(path, weights_only=True, map_location="cpu")
            if (
                data["provenance"]["design"] != file_hash(REHEARSAL)
                or data["provenance"]["part"] != part
            ):
                raise ValueError("Incompatible rehearsal bank")
            fingerprints["rehearsal_" + part] = file_hash(path)
            if part == "fit":
                all_rows = banks["fit"] + data["rows"]
                rehearsal_pools = {
                    family: [r for r in all_rows if r["family"] == family]
                    for family in ("revision", "archive", "ordinary")
                }
            else:
                retention = {
                    family: [r for r in data["rows"] if r["family"] == family]
                    for family in ("archive", "ordinary")
                }
    torch.manual_seed(cfg["seed"])
    template = torch.load(BASE / "reader.pt", map_location="cpu", weights_only=True)
    model = RuleReader(template["inputs"]).to(device)
    missing, extra = model.load_state_dict(template["weights"], strict=False)
    params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if extra or set(missing) != {name for name, _ in params}:
        raise ValueError("Expected exactly the new reasoner weights to be trainable")
    opt = torch.optim.AdamW([p for _, p in params], lr=0.00035)
    prov = {
        "design": file_hash(DESIGN),
        "parent": file_hash(BASE / "reader.pt"),
        "banks": fingerprints,
        "seed": cfg["seed"],
        "trainable_parameters": sum(p.numel() for _, p in params),
        "reader_parameters": sum(p.numel() for p in model.parameters()),
    }
    if source_banks:
        prov["rehearsal_design"] = file_hash(REHEARSAL)
    folder = run / "training"
    folder.mkdir(exist_ok=True)
    log, last = folder / "fit.json", folder / "last.pt"
    step0 = restore_checkpoint(last, model, opt, prov) if last.exists() else 0
    hist = (
        [r for r in json.loads(log.read_text())["history"] if r["step"] <= step0]
        if step0
        else []
    )
    control = SpanPolicy.from_bundle(template).to(device).eval()

    def assess(reader, step):
        metrics = {"step": step, **score(reader, banks["calibration"], device)}
        if retention:
            metrics["retention"] = {
                k: score(reader, rows, device) for k, rows in retention.items()
            }
        return metrics

    if not hist:
        hist.append(assess(control, 0))
    for step in range(step0 + 1, cfg["steps"] + 1):
        model.train()
        rng = random.Random(cfg["seed"] + step)
        if rehearsal_pools:
            rows = [
                r
                for family in ("revision", "archive", "ordinary")
                for r in rng.sample(rehearsal_pools[family], 4)
            ]
        else:
            rows = rng.sample(banks["fit"], 12)
        x, g, y, day, field = collate(rows, device)
        bank = model.publish(x, g)
        sent, _, _ = model(bank, day, field)
        target = y[:, :, 0] + 1
        loss = F.cross_entropy(sent.flatten(0, 1), target.flatten(), reduction="none")
        importance = 1.0 + 2.0 * (target.flatten() == 0)
        stale = pad_sequence([r["stale"] for r in rows], batch_first=True).to(device)
        valid = bank[3]
        status = bank[0][:, 1:, -1]
        loss = (
            loss * importance
        ).sum() / importance.sum() + F.binary_cross_entropy_with_logits(
            status[valid], stale[valid].float()
        )
        if rehearsal_pools:
            with torch.no_grad():
                teacher, _, _ = control(
                    control.publish(x[4:], g[4:]), day[4:], field[4:]
                )
                reliable = teacher.argmax(-1) == target[4:]
            # Some batches have fewer sentences in the last eight passages.
            student = sent[4:, :, : teacher.size(-1)]
            dist = F.kl_div(
                (student / 2).log_softmax(-1),
                (teacher / 2).softmax(-1),
                reduction="none",
            ).sum(-1)
            loss = loss + 4 * (dist * reliable).sum() / reliable.sum().clamp_min(1)
        opt.param_groups[0]["lr"] = (
            0.000035 + 0.000315 * (1 + math.cos(math.pi * step / cfg["steps"])) / 2
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for _, p in params], 1.0, error_if_nonfinite=True
        )
        opt.step()
        if step % cfg["interval"] == 0:
            hist.append(assess(model, step))
            dest = folder / f"reader-{step:06d}.pt"
            tmp = dest.with_suffix(".tmp")
            torch.save(
                {
                    **template,
                    "weights": model.state_dict(),
                    "sentence_reasoner": True,
                    "reasoning_step": step,
                },
                tmp,
            )
            tmp.replace(dest)
            tmp = log.with_suffix(".tmp")
            write_json(tmp, {"provenance": prov, "history": hist})
            tmp.replace(log)
            save_checkpoint(last, model, opt, step, prov)
    eligible = hist[1:]
    qualifies = True
    if retention:

        def deficit(row):
            return max(
                max(
                    0,
                    hist[0]["retention"][k]["supported_exact"]
                    - row["retention"][k]["supported_exact"],
                )
                / row["retention"][k]["supported"]
                for k in retention
            )

        best_deficit = min(map(deficit, eligible))
        qualifies = best_deficit == 0
        eligible = [r for r in eligible if deficit(r) == best_deficit]
    winner = max(
        eligible,
        key=lambda r: (rate(r), r["supported_exact"] + r["missing_null"], -r["step"]),
    )
    path = folder / f"reader-{winner['step']:06d}.pt"
    write_json(
        folder / "selection.json",
        {
            "path": str(path),
            "sha256": file_hash(path),
            "selected": winner,
            **({"passes_retention": qualifies} if retention else {}),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--rehearse-with",
        type=Path,
        help="Use the original fit/calibration banks alongside this run's rehearsal banks",
    )
    args = p.parse_args()
    with (args.run / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(args.run, args.device, args.rehearse_with)
