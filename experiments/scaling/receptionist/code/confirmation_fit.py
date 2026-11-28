"""Fit the seven-stream acoustic projection on aligned question/statement contrasts."""

import argparse
import fcntl
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash
from src.codec import FRAME, MimiCodec

from .acoustic_code_fit import targets
from .admission import verify_rows
from .clause_data import FOLDER
from .confirmation_data import TRAIN, scripts
from .corpus import ROOT, WORK, write_json
from .listener_review import read
from .refine_voice import atomic_save
from .voice import CODEC, Speaker, read_pcm

DESIGN = ROOT / "data/confirmation-contours.json"


def admitted(split):
    folder = WORK / FOLDER / split
    rows = read(folder / "manifest.json")
    verify_rows(split, "target_voice", rows, speech_folder=FOLDER)
    if [r["text"] for r in rows] != scripts()[split]:
        raise ValueError("Unexpected confirmation texts")
    return folder, rows


def reference_codes(codec, folder, row):
    frames = math.ceil(sum(row["durations"]) * 600 / FRAME) + 2
    pcm = read_pcm(folder / row["wav"])
    if len(pcm) != sum(row["durations"]) * 600 + 12000 or pcm[-12000:].any():
        raise ValueError("Incomplete reference or trailing silence")
    signal = torch.from_numpy(pcm[: frames * FRAME].astype(np.float32) / 32768)
    return codec.model.encode(signal[None, None].to(codec.device))[0].T


def match_frames(positions, source, dest, frames):
    """Map frame centers through corresponding phone boundaries, retaining post-roll."""
    starts = np.r_[0, np.cumsum(source)]
    other = np.r_[0, np.cumsum(dest)]
    ticks = (np.asarray(positions) + 0.5) * FRAME / 600
    ix = np.searchsorted(starts[1:], ticks, side="right").clip(0, len(source) - 1)
    phase = (ticks - starts[ix]) / source[ix]
    aligned = np.where(
        ticks >= starts[-1],
        other[-1] + ticks - starts[-1],
        other[ix] + phase * dest[ix],
    )
    return np.floor(aligned * 600 / FRAME).astype(int).clip(0, frames - 1)


@torch.no_grad()
def fixed_features(speaker, row, codes, books):
    model = speaker.model
    device = model.mean.device
    phones = torch.as_tensor(row["phones"], device=device)[None]
    state, logdur, _ = model.timings(
        phones, torch.tensor([phones.size(1)], device=device)
    )
    duration = logdur.exp().round().clamp(1, 40)
    n = (duration.sum(1) * 600 / FRAME).ceil().long() + 2
    z, _, _ = model.generate(state, duration, n)
    raw = (z * model.std + model.mean).transpose(1, 2)
    base = speaker.codec.model.quantizer.rvq_rest.input_proj(raw)
    parent = base + model.acoustic_residual(z.transpose(1, 2))
    free_dur = duration[0].cpu().numpy()
    aligned = match_frames(
        np.arange(z.size(1)), free_dur, np.asarray(row["durations"]), len(codes)
    )
    ids = codes[torch.as_tensor(aligned, device=device), 1:]
    target = books[torch.arange(7, device=device), ids].sum(1)
    return {
        "z": z[0],
        "base": base[0].T,
        "target": target,
        "parent": parent[0].T,
        "duration": free_dur,
    }


@torch.no_grad()
def prepare(speaker, cfg):
    folder, rows = admitted(TRAIN)
    codec = speaker.codec
    q = codec.model.quantizer.rvq_rest
    books = torch.stack([layer.embedding for layer in q.vq.layers[: q.n_q]])
    if len(books) != 7:
        raise ValueError("Expected seven acoustic streams")
    facts, manifests = targets(("train", "train-phrase-coverage"))
    manifests[TRAIN] = file_hash(folder / "manifest.json")
    bank = []
    pairs = []
    for statement, question in zip(rows[::2], rows[1::2], strict=True):
        if (statement["text"][:-1] + "?", statement["phones"][:-2]) != (
            question["text"],
            question["phones"][:-2],
        ) or statement["text"][-1] != ".":
            raise ValueError("The pair must differ only in its terminal punctuation")
        i = len(bank)
        for r in (statement, question):
            bank.append(
                fixed_features(speaker, r, reference_codes(codec, folder, r), books)
            )
        a, b = bank[i : i + 2]
        end = a["duration"][:-2].sum() * 600 / FRAME
        last = math.ceil(end - 0.5) - 1
        if last < cfg["terminal_frames"] - 1:
            raise ValueError("Insufficient aligned content frames")
        ix = np.arange(last - cfg["terminal_frames"] + 1, last + 1)
        jx = match_frames(ix, a["duration"], b["duration"], len(b["z"]))
        pairs.append(np.stack([ix, jx]))
    pools = []
    for split in facts:
        start = len(bank)
        for r in facts[split]:
            bank.append(fixed_features(speaker, r, r["codes"].to(codec.device), books))
        pools.append(range(start, len(bank)))
    data = {
        k: pad_sequence([v[k] for v in bank], batch_first=True)
        for k in ("z", "base", "target", "parent")
    }
    sizes = torch.tensor([len(v["z"]) for v in bank], device=codec.device)
    data["mask"] = (
        torch.arange(int(sizes.max()), device=codec.device)[None] < sizes[:, None]
    )
    return data, pools, torch.as_tensor(np.stack(pairs), device=codec.device), manifests


def fit(run, device, arm):
    run.mkdir(exist_ok=True, parents=True)
    cfg = read(DESIGN)
    weight = Path(cfg["parent"])
    if file_hash(weight) != cfg["sha256"]:
        raise ValueError("Wrong parent voice")
    codec = MimiCodec(device, weights=CODEC)
    speaker = Speaker(weight, device, codec=codec)
    model = speaker.model.requires_grad_(False)
    data, pools, positions, manifests = prepare(speaker, cfg)
    head = model.acoustic_residual.requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg["peak_lr"])
    settings = {
        "design": file_hash(DESIGN),
        "arm": arm,
        "parent": file_hash(weight),
        "codec": file_hash(CODEC),
        "manifests": manifests,
        "target_banks": {
            k: file_hash(WORK / FOLDER / k / "codec.pt")
            for k in ("train", "train-phrase-coverage")
        },
        "trainer": file_hash(Path(__file__)),
        "trainable": sum(p.numel() for p in head.parameters()),
    }
    history, step0 = [], 0
    folder = run / "training"
    folder.mkdir(exist_ok=True)
    last = folder / "last.pt"
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved["settings"] != settings:
            raise ValueError("Resume requires the same run inputs and objective")
        step0, history = saved["step"], saved["history"]
        head.load_state_dict(saved["head"])
        opt.load_state_dict(saved["optimizer"])
    parent = torch.load(weight, map_location="cpu", weights_only=True)
    count = cfg["pairs_per_step"]
    pair_axis = torch.arange(count, device=device)[:, None]
    sums = torch.zeros(3, device=device)
    for step in range(step0 + 1, cfg["steps"] + 1):
        rng = random.Random(cfg["seed"] + step)
        picks = rng.sample(range(len(positions)), count)
        ids = [i for p in picks for i in (2 * p, 2 * p + 1)]
        ids.extend(
            rng.choice(pools[j % len(pools)]) for j in range(cfg["facts_per_step"])
        )
        ids = torch.tensor(ids, device=device)
        pred = data["base"][ids] + head(data["z"][ids].transpose(1, 2)).transpose(1, 2)
        truth = data["target"][ids]
        mask = data["mask"][ids, :, None]
        scale = (truth.abs() * mask).sum().clamp_min(1e-6)
        absolute = ((pred - truth).abs() * mask).sum() / scale
        fact = slice(2 * count, None)
        anchor = ((pred[fact] - data["parent"][ids[fact]]).abs() * mask[fact]).sum() / (
            truth[fact].abs() * mask[fact]
        ).sum().clamp_min(1e-6)
        frame = positions[picks]
        err = pred - truth
        diff = err[2 * pair_axis + 1, frame[:, 1]] - err[2 * pair_axis, frame[:, 0]]
        contrast = diff.abs().mean() / (scale / (mask.sum() * truth.size(-1)))
        loss = absolute + cfg["factual_anchor_weight"] * anchor
        if arm == "contrast":
            loss = loss + cfg["contrast_weight"] * contrast
        opt.param_groups[0]["lr"] = (
            cfg["floor_lr"]
            + (cfg["peak_lr"] - cfg["floor_lr"])
            * (1 + math.cos(math.pi * step / cfg["steps"]))
            / 2
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sums += torch.stack((absolute, contrast, anchor)).detach()
        if step % cfg["save_every"] == 0:
            history.append(
                dict(
                    zip(
                        ("step", "absolute", "contrast", "factual_drift"),
                        (step, *(sums / cfg["save_every"]).tolist()),
                        strict=True,
                    )
                )
            )
            sums.zero_()
            if step % cfg["snapshot_every"] == 0:
                atomic_save(
                    {
                        **parent,
                        "weights": model.state_dict(),
                        "confirmation_steps": step,
                    },
                    folder / f"voice-step-{step:06d}.pt",
                )
            atomic_save(
                {
                    "step": step,
                    "settings": settings,
                    "head": head.state_dict(),
                    "optimizer": opt.state_dict(),
                    "history": history,
                },
                last,
            )
            receipt = folder / "fit.tmp"
            write_json(
                receipt, {"settings": settings, "step": step, "history": history}
            )
            receipt.replace(folder / "fit.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("absolute", "contrast"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(exist_ok=True, parents=True)
    with (a.run / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(a.run, a.device, a.arm)
