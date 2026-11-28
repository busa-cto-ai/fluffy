"""Fit local phoneme timing on matched punctuation with the acoustic renderer frozen."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .admission import verify_rows
from .corpus import WORK, write_json
from .refine_voice import atomic_save
from .teacher import VOICE, phone_ids
from .timing_data import ARTIFACT, INDEX
from .voice import AcousticRenderer


@torch.inference_mode()
def examples(model, rows, comma, device):
    # The fixed speech context is identical for all training steps.
    boundaries = {
        r["text"].replace(",", ""): r["phones"].index(comma)
        for r in rows
        if comma in r["phones"]
    }
    phones = pad_sequence(
        [torch.tensor(r["phones"]) for r in rows], batch_first=True
    ).to(device)
    duration = (
        pad_sequence([torch.tensor(r["durations"]) for r in rows], batch_first=True)
        .float()
        .to(device)
    )
    lengths = torch.tensor([len(r["phones"]) for r in rows], device=device)
    positions = torch.arange(phones.size(1), device=device)
    valid = positions[None] < lengths[:, None]
    boundary = torch.tensor(
        [boundaries.get(r["text"].replace(",", ""), -100) for r in rows], device=device
    )
    comma_present = (phones == comma).any(1)
    # Equal word neighborhoods on both sides of the optional comma.
    local = (
        valid
        & (positions >= boundary[:, None] - 4)
        & (positions < (boundary + 4 + comma_present.long())[:, None])
    )
    states, base = [], []
    for i in range(0, len(rows), 32):
        hidden, logdur, _ = model.timings(phones[i : i + 32], lengths[i : i + 32])
        states.append(hidden.masked_fill(~valid[i : i + 32, :, None], 0))
        base.append(logdur)
    return torch.cat(states), torch.cat(base), duration, valid, local


def tensors(model, rows, comma, device):
    # Tensors saved for backpropagation must be normal tensors.
    return tuple(x.clone() for x in examples(model, rows, comma, device))


def terms(adapter, batch):
    h, base, target, valid, local = batch
    delta = adapter(h.transpose(1, 2)).squeeze(1)
    logdur = base + delta
    weight = valid.float() + 2 * local.float()
    phone = (
        (logdur - target.clamp_min(1).log()).square() * weight
    ).sum() / weight.sum()
    timing = logdur.clamp(0, math.log(40)).exp()
    region = ((timing - target) * local).sum(1)
    has = local.any(1)
    # Duration units are 25 ms. A 100 ms neighborhood error is one loss unit.
    boundary = (
        F.smooth_l1_loss(region / 4, torch.zeros_like(region), reduction="none") * has
    ).sum() / has.sum().clamp_min(1)
    anchor = (delta.square() * valid).sum() / valid.sum()
    return phone + 0.25 * boundary, anchor


@torch.no_grad()
def validate(adapter, calibration, facts):
    h, base, target, valid, local = calibration
    prediction = (
        (base + adapter(h.transpose(1, 2)).squeeze(1)).exp().round().clamp(1, 40)
    )
    local_error = 25 * (((prediction - target) * local).sum(1)).abs().mean().item()
    h, base, target, valid, local = facts
    prediction = (
        (base + adapter(h.transpose(1, 2)).squeeze(1)).exp().round().clamp(1, 40)
    )
    drift = (
        25
        * ((prediction - base.exp().round().clamp(1, 40)).abs() * valid).sum().item()
        / valid.sum().item()
    )
    return {
        "boundary_mae_ms": local_error,
        "fact_phone_change_ms": drift,
        "score": local_error + 2 * drift,
    }


def run(parent, out, device, steps):
    if steps < 1:
        raise ValueError("Expected a positive training length")
    torch.manual_seed(621)
    saved = torch.load(parent, weights_only=True, map_location="cpu")
    if (
        saved.get("timing_residual")
        or saved["language"] != "en"
        or saved["voice"] != VOICE
    ):
        raise ValueError("Expected an unadapted single English voice")
    model = AcousticRenderer(timing_residual=True).eval().to(device)
    missing, extra = model.load_state_dict(saved["weights"], strict=False)
    if extra or set(missing) != {
        "timing_residual." + k for k in model.timing_residual.state_dict()
    }:
        raise ValueError("Expected exactly the new timing weights")
    model.requires_grad_(False)
    adapter = model.timing_residual
    admitted = json.loads(INDEX.read_text())
    if admitted["language"] != "en" or admitted["voice"] != VOICE:
        raise ValueError("Unexpected timing supervision")
    sources = {}
    hashes = {}
    for split in ("train", "train-rich", "development"):
        path = WORK / "speech" / split / "manifest.json"
        rows = json.loads(path.read_text())
        verify_rows(split, "target_voice", rows)
        sources[split] = rows
        hashes[split] = file_hash(path)
    for split in ("train", "calibration"):
        path = ARTIFACT / (split + ".jsonl")
        if file_hash(path) != admitted["splits"][split]["sha256"]:
            raise ValueError("Changed timing targets")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if not all(r["split"] == split for r in rows):
            raise ValueError("Overlapping timing partitions")
        sources["paired-" + split] = rows
        hashes["paired-" + split] = file_hash(path)
    if {row["text"] for row in sources["paired-calibration"]} & {
        row["text"]
        for k in ("train", "train-rich", "paired-train")
        for row in sources[k]
    }:
        raise ValueError("Calibration text found in training")
    (comma,) = saved["lexicon"][","]
    for rows in sources.values():
        if any(
            r["phones"] != phone_ids(r["text"], saved["lexicon"])
            or len(r["phones"]) != len(r["durations"])
            or min(r["durations"]) < 1
            for r in rows
        ):
            raise ValueError("Teacher alignment and checkpoint lexicon disagree")
    banks = {k: tensors(model, v, comma, device) for k, v in sources.items()}
    adapter.requires_grad_(True)
    opt = torch.optim.AdamW(adapter.parameters(), lr=0.00025)
    out.mkdir(parents=True, exist_ok=True)
    provenance = {
        "seed": 621,
        "parent_sha256": file_hash(parent),
        "manifests": hashes,
        "steps": steps,
        "trainable": sum(p.numel() for p in adapter.parameters()),
        "batch_draws": {"train": 8, "train-rich": 8, "paired-train": 16},
    }

    def assess(step):
        return {
            "step": step,
            **validate(adapter, banks["paired-calibration"], banks["development"]),
        }

    last = out / "last.pt"
    start = restore_checkpoint(last, adapter, opt, provenance) if last.exists() else 0
    history = (
        [
            r
            for r in json.loads((out / "fit.json").read_text())["history"]
            if r["step"] <= start
        ]
        if start
        else [assess(0)]
    )
    best = min(r["score"] for r in history)

    def save_voice(step):
        atomic_save(
            {
                **saved,
                "weights": model.state_dict(),
                "timing_residual": True,
                "timing_parent_sha256": provenance["parent_sha256"],
                "timing_step": step,
            },
            out / "voice.pt",
        )

    if not start:
        save_voice(0)
    for step in range(start + 1, steps + 1):
        rng = torch.Generator().manual_seed(621 + step)
        opt.zero_grad(set_to_none=True)
        for name, n in provenance["batch_draws"].items():
            src = banks[name]
            ix = torch.randint(len(src[0]), (n,), generator=rng).to(device)
            supervised, drift = terms(adapter, [x[ix] for x in src])
            # Protect the factual utterances on which the parent waveform model was fit.
            loss = supervised + (2.0 if name == "train" else 0.05) * drift
            (loss * n / 32).backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.param_groups[0]["lr"] = 1e-5 + 0.00012 * (
            1 + math.cos(math.pi * step / steps)
        )
        opt.step()
        if step % 500 == 0 or step == steps:
            row = assess(step)
            history.append(row)
            if row["score"] < best:
                best = row["score"]
                save_voice(step)
            tmp = out / "fit.tmp.json"
            write_json(tmp, {"provenance": provenance, "history": history})
            tmp.replace(out / "fit.json")
            save_checkpoint(last, adapter, opt, step, provenance)
    print(
        "Completed",
        steps,
        "timing updates; selected",
        min(history, key=lambda r: r["score"]),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    run(a.parent, a.out, a.device, a.steps)
