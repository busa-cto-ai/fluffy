"""Prepare, fit and calibrate causal end-of-turn decisions with training recordings only."""

import argparse
import fcntl
import hashlib
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from experiments.phase_b.b2_duplex.code.listener import QUIET_TICKS, RMS_GATE, features
from src.admission import file_hash
from src.codec import FRAME, MimiCodec

from .admission import verify_rows
from .corpus import ROOT, WORK, write_json
from .listener_review import read
from .refine_voice import atomic_save
from .turn_completion import CompletionGate, boundary_features
from .voice import CODEC, read_pcm
from .weekday_fit import parent_listener
from .weekday_states import load

DESIGN = ROOT / "data/turn-completion.json"


def voiced_frames(frames):
    return np.flatnonzero(
        np.sqrt(np.square(frames.astype(np.float64)).mean(1)) / 32768 >= RMS_GATE
    )


def partition(text):
    return (
        "calibration"
        if int.from_bytes(hashlib.sha256(text.casefold().encode()).digest()[:4], "big")
        % 5
        == 0
        else "fit"
    )


@torch.inference_mode()
def prepare(run, device):
    cfg = read(DESIGN)
    listener = parent_listener().to(device)
    codec = MimiCodec(device, weights=CODEC)
    rows = []
    values = []
    sources = {}
    for split in cfg["training_splits"]:
        root = WORK / "callers" / split
        meta = read(root / "manifest.json")
        verify_rows(split, "input", meta)
        sources[split] = file_hash(root / "manifest.json")
        # Natural internal pauses occur in the neural voices in these splits.
        meta = [r for r in meta if "_" in r["speaker"]]
        for start in range(0, len(meta), 12):
            batch = meta[start : start + 12]
            signals = []
            active = []
            for r in batch:
                pcm = read_pcm(root / r["wav"])
                frames = np.pad(pcm, (0, -len(pcm) % FRAME)).reshape(-1, FRAME)
                active.append(voiced_frames(frames))
                signals.append(torch.from_numpy(frames.astype(np.float32) / 32768))
            x = pad_sequence(signals, batch_first=True).to(device)
            with codec.model.streaming(len(batch)):
                codes = torch.cat(
                    [codec.model.encode(frame[:, None]) for frame in x.unbind(1)], -1
                )
            raw = features(codec, codes).float()
            for i, (r, ticks) in enumerate(zip(batch, active, strict=True)):
                segments = np.split(
                    ticks, np.flatnonzero(np.diff(ticks) > QUIET_TICKS) + 1
                )
                # Include the final decision after earlier speech was kept, and
                # rehearse the suffix seen when the previous pause was committed.
                for j, segment in enumerate(segments):
                    end = int(segment[-1]) + QUIET_TICKS + 1
                    beginnings = {
                        max(0, int(segments[0][0]) - 2),
                        max(0, int(segment[0]) - 2),
                    }
                    for left in sorted(beginnings):
                        seq = raw[i : i + 1, left:end]
                        if seq.size(1) != end - left or end > len(signals[i]):
                            raise ValueError(
                                "Training recording lacks final quiet frames"
                            )
                        values.append(boundary_features(listener, seq).cpu()[0])
                        rows.append(
                            {
                                "id": r["id"],
                                "speaker": r["speaker"],
                                "text": r["text"],
                                "split": split,
                                "partition": partition(r["text"]),
                                "commit": int(j == len(segments) - 1),
                                "spoken_ticks": end - left - QUIET_TICKS,
                                "source": r["sha256"],
                            }
                        )
    atomic_save(
        {
            "features": torch.stack(values),
            "rows": rows,
            "sources": sources,
            "design": file_hash(DESIGN),
            "codec": file_hash(CODEC),
            "listener": cfg["listener_sha256"],
        },
        run / "boundaries.pt",
    )


def counts(pred, labels):
    return {
        "hold_correct": int(((~pred) & (~labels)).sum()),
        "holds": int((~labels).sum()),
        "commit_correct": int((pred & labels).sum()),
        "commits": int(labels.sum()),
    }


def balanced(m):
    return (m["hold_correct"] / m["holds"] + m["commit_correct"] / m["commits"]) / 2


def train(run):
    cfg = read(DESIGN)
    bank = load(run / "boundaries.pt")
    if bank["design"] != file_hash(DESIGN) or bank["listener"] != file_hash(
        Path(cfg["parent"]) / "listener.pt"
    ):
        raise ValueError("Training provenance changed")
    metadata = bank["rows"]
    y = torch.tensor([r["commit"] for r in metadata], dtype=torch.bool)
    cal = torch.tensor([r["partition"] == "calibration" for r in metadata])
    by_class = [torch.where((~cal) & (y == v))[0] for v in (False, True)]
    timings = torch.tensor([r["spoken_ticks"] for r in metadata], dtype=torch.float32)[
        :, None
    ].log1p()
    result = {}
    for arm, x in (("acoustic", bank["features"]), ("duration", timings)):
        torch.manual_seed(cfg["seed"])
        model = CompletionGate(arm)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        folder = run / arm
        folder.mkdir(exist_ok=True)
        snap = folder / "last.pt"
        provenance = {
            "bank": file_hash(run / "boundaries.pt"),
            "trainer": file_hash(Path(__file__)),
            "network": file_hash(Path(__file__).with_name("turn_completion.py")),
        }
        state = {"step": 0, "score": -1.0, "curve": [], "provenance": provenance}
        if snap.exists():
            state = load(snap)
            if state["provenance"] != provenance:
                raise ValueError("Incompatible completion checkpoint")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
        for step in range(state["step"] + 1, cfg["steps"] + 1):
            gen = torch.Generator().manual_seed(cfg["seed"] + step)
            idx = torch.cat(
                [ii[torch.randint(len(ii), (32,), generator=gen)] for ii in by_class]
            )
            optimizer.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(model(x[idx]), y[idx].float()).backward()
            optimizer.step()
            if step % cfg["checkpoint_interval"] == 0:
                with torch.inference_mode():
                    m = counts(model(x[cal]) >= 0, y[cal])
                state["curve"].append({"step": step, **m})
                if balanced(m) > state["score"]:
                    state.update(
                        best=deepcopy(model.state_dict()),
                        score=balanced(m),
                        selected=step,
                    )
                state.update(
                    step=step,
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                )
                atomic_save(state, snap)
        model.load_state_dict(state["best"])
        target = folder / "completion.pt"
        atomic_save(
            {"kind": arm, "model": model.state_dict(), "listener": bank["listener"]},
            target,
        )
        result[arm] = {
            "step": state["selected"],
            "weights": file_hash(target),
            "trainable": sum(p.numel() for p in model.parameters()),
            "curve": state["curve"],
            "fit": counts(model(x[~cal]) >= 0, y[~cal]),
            "calibration": counts(model(x[cal]) >= 0, y[cal]),
        }
    write_json(
        ROOT / "results/turn-completion-training.json",
        {
            "arms": result,
            "sources": bank["sources"],
            "recordings": len({r["source"] for r in metadata}),
            "inputs": len(y),
            "partitions": "disjoint scripts",
            "protocol": file_hash(DESIGN),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("action", choices=("prepare", "train"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    with (a.run / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if a.action == "prepare":
            prepare(a.run, a.device)
        else:
            train(a.run)
