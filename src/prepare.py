"""Encode aligned mono 24 kHz WAV trajectories with the pinned frozen streaming Mimi."""

import argparse
import hashlib
import json
import tempfile
import wave
from pathlib import Path

import numpy as np
import torch

from .admission import Admission
from .codec import (
    FRAME,
    RATE,
    REPO,
    REVISION,
    WEIGHTS,
    MimiCodec,
)
from .model import Config
from .trajectory import compile_session

CODEC = f"{REPO}@{REVISION}/{WEIGHTS}"


def encode(codec, path):
    codes = []
    with wave.open(str(path)) as wav, codec.stream():
        if wav.getparams()[:3] != (1, 2, RATE):
            raise ValueError(f"Expected mono PCM16 at 24 kHz: {path}")
        count = wav.getnframes()
        while pcm := wav.readframes(FRAME):
            frame = (
                np.frombuffer(pcm.ljust(FRAME * 2, b"\0"), dtype="<i2").astype(
                    "float32"
                )
                / 32768
            )
            z = codec.model.encode(torch.from_numpy(frame).to(codec.device)[None, None])
            if z.shape != (1, 8, 1):
                raise ValueError("Mimi must emit exactly one eight-codebook frame")
            codes.append(z[0, :, 0].to("cpu", torch.int16))
    if not codes:
        raise ValueError(f"Empty WAV: {path}")
    return torch.stack(codes), count


def prepare(manifest, out, device):
    rows = [
        json.loads(line) for line in manifest.read_text().splitlines() if line.strip()
    ]
    ids = [r["session_id"] for r in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected unique session IDs")
    admission = Admission()
    for row in rows:
        admission.source(manifest.parent, row, {"paired"})
    _encode_pairs(rows, manifest.parent, out, device)


def _encode_pairs(rows, root, out, device):
    codec = MimiCodec(device, threads=2 if device == "cpu" else None)
    index = []
    for row in rows:
        user, n = encode(codec, root / row["user_wav"])
        assistant, m = encode(codec, root / row["assistant_wav"])
        if n != m:
            raise ValueError("Track sample counts must match")
        sample = {
            k: row[k] for k in ("session_id", "events", "actions", "pack", "role")
        }
        if "group" in row:
            sample["group"] = row["group"]
        if "backpressure" in row:
            sample["backpressure"] = row["backpressure"]
        if "visible" in row:
            sample["visible"] = {int(t): v for t, v in row["visible"].items()}
        active = torch.zeros(len(user), dtype=torch.bool)
        for a, b in row["speech_intervals"]:
            if not 0 <= a < b <= len(user):
                raise ValueError("Invalid half-open speech interval")
            active[a:b] = True
        sample.update(user=user, assistant=assistant, active=active, codec=CODEC)
        compile_session(sample, Config())
        file = f"session-{len(index):06d}.pt"
        torch.save(sample, out / file)
        index.append(
            {
                "session_id": row["session_id"],
                **({"group": row["group"]} if "group" in row else {}),
                "file": file,
                "ticks": len(user),
                "sha256": hashlib.sha256((out / file).read_bytes()).hexdigest(),
            }
        )
    (out / "index.json").write_text(
        json.dumps({"codec": CODEC, "sessions": index}, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    if args.out.exists():
        p.error("--out must be a new directory")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        dest = Path(temp) / "ready"
        dest.mkdir()
        prepare(args.manifest, dest, args.device)
        dest.rename(args.out)
