"""Fit a complete-schedule gate on frozen listener states and synthetic callers only."""

import argparse
import fcntl
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint
from src.codec import FRAME, MimiCodec
from src.context import Pack

from .admission import verify_rows
from .callers import AcousticPolicy, HoursReadout
from .corpus import ROOT, WORK, write_json
from .field_fit import Capture, batch
from .hours_data import BOTH, TRAIN, training
from .listener_review import read
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .voice import CODEC, read_pcm
from .weekday_fit import parent_listener
from .weekday_states import load

DESIGN = ROOT / "data/human-hours.json"


def telephone(pcm):
    filtered = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "s16le",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-af",
            "highpass=f=300,lowpass=f=3400,aresample=8000,aresample=24000",
            "-f",
            "s16le",
            "pipe:1",
        ],
        input=pcm.tobytes(),
        capture_output=True,
        check=True,
    )
    return np.frombuffer(filtered.stdout, dtype="<i2")


@torch.inference_mode()
def capture(engine, pcm, grace):
    scene = Capture(
        engine, Pack({"scope": "input", "documents": []}), endpoint_grace_ticks=grace
    )
    scene.decisions = []
    try:
        frames = np.pad(pcm, (0, -len(pcm) % FRAME + 6 * FRAME)).reshape(-1, FRAME)
        for frame in frames:
            scene.step(frame)
        return scene.decisions
    finally:
        scene.close()


def action(run, device):
    cfg = read(DESIGN)
    source = WORK / "callers" / TRAIN
    rows = read(source / "manifest.json")
    if [{k: r[k] for k in q} for r, q in zip(rows, training(), strict=True)] != list(
        training()
    ):
        raise ValueError(
            "Training manifest differs from the labeled question generator"
        )
    verify_rows(TRAIN, "input", rows)
    original = parent_listener()
    dependencies = (
        DESIGN,
        Path(__file__),
        Path(__file__).with_name("callers.py"),
        Path(__file__).with_name("session.py"),
        source / "manifest.json",
        BASE / "listener.pt",
        CODEC,
    )
    inputs = {p.name: file_hash(p) for p in dependencies}
    if inputs["listener.pt"] != cfg["listener"]:
        raise ValueError("Wrong parent checkpoint")
    path = run / "training-states.pt"
    if not path.exists():
        engine = SimpleNamespace(
            device=device,
            listener=original.to(device),
            input=MimiCodec(device, weights=CODEC),
        )
        ds = {"rows": [], "states": [], "excluded": [], "inputs": inputs}
        for row in rows:
            pcm = read_pcm(source / row["wav"])
            pair = [
                capture(engine, audio, cfg["endpoint_grace_ticks"])
                for audio in (pcm, telephone(pcm))
            ]
            if all(len(turns) == 1 for turns in pair):
                for channel, turns in zip(("clean", "telephone"), pair, strict=True):
                    ds["rows"].append(dict(row, channel=channel))
                    ds["states"].append(turns[0])
            else:
                ds["excluded"].append(row["id"])
        atomic_save(ds, path)
        original.cpu()
        del engine
    ds = load(path)
    if ds["inputs"] != inputs:
        raise ValueError("Cached training states have different provenance")
    rehearsal = Path("runs/receptionist-weekday-speakers-01/rehearsal.pt")
    if file_hash(rehearsal) != cfg["rehearsal"]:
        raise ValueError("Wrong rehearsal inventory")
    old = load(rehearsal)
    if {r["split"] for r in old["rows"]} != {"train", "train-extra"} or any(
        r["field"] >= BOTH for r in old["rows"]
    ):
        raise ValueError("Invalid single-field rehearsal data")
    pools = [
        batch(
            ds,
            device,
            [i for i, r in enumerate(ds["rows"]) if (r["field"] == BOTH) == positive],
        )
        for positive in (True, False)
    ]
    pools.append(batch(old, device))
    torch.manual_seed(cfg["seed"])
    head = HoursReadout(original.pool.in_features).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.001)
    checkpoint = run / "last.pt"
    provenance = dict(inputs, features=file_hash(path), rehearsal=cfg["rehearsal"])
    start = (
        restore_checkpoint(checkpoint, head, opt, provenance)
        if checkpoint.exists()
        else 0
    )
    for step in range(start + 1, cfg["steps"] + 1):
        gen = torch.Generator().manual_seed(cfg["seed"] + step)
        opt.zero_grad(set_to_none=True)
        for (x, n, labels), size in zip(pools, (24, 24, 16), strict=True):
            take = torch.randint(len(n), (size,), generator=gen).to(device)
            logits = head(x[take], n[take]).flatten()
            (
                F.binary_cross_entropy_with_logits(
                    logits, (labels[take] == BOTH).float()
                )
                * (size / 64)
            ).backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1)
        opt.param_groups[0]["lr"] = 0.0001 + 0.0009 * (1 - step / cfg["steps"])
        opt.step()
        if step % cfg["checkpoint_interval"] == 0:
            save_checkpoint(checkpoint, head, opt, step, provenance)
    with torch.inference_mode():
        correct = []
        for x, n, y in pools:
            logits = torch.cat(
                [head(a, b) for a, b in zip(x.split(64), n.split(64), strict=True)]
            ).flatten()
            correct.append(
                {"correct": int(((logits > 0) == (y == BOTH)).sum()), "total": len(y)}
            )
    original.hours = head.cpu()
    export = run / "listener.pt"
    atomic_save(original.state_dict(), export)
    loaded = AcousticPolicy.from_weights(load(export))
    if not all(
        torch.equal(v, loaded.state_dict()[k])
        for k, v in load(BASE / "listener.pt").items()
    ):
        raise ValueError("Unexpected change to frozen speech parameters")
    write_json(
        ROOT / "results/human-hours-training.json",
        {
            "updates": cfg["steps"],
            "trainable": sum(p.numel() for p in head.parameters()),
            "excluded": ds["excluded"],
            "fit": dict(zip(("both", "single", "rehearsal"), correct, strict=True)),
            "provenance": provenance,
            "listener": file_hash(export),
            "checkpoint": file_hash(checkpoint),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        action(args.run, args.device)
