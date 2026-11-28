"""Replay the same two-turn development recording across one complete codec-frame period."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from experiments.phase_b.b2_duplex.code.listener import features
from src.admission import file_hash
from src.codec import FRAME, MimiCodec

from .callers import AcousticPolicy
from .corpus import DAYS, FIELDS, SERVICES, write_json
from .turn_features import endpoint
from .voice import CODEC, read_pcm


@torch.inference_mode()
def compare(panel, checkpoints, out, device):
    (trial,) = json.loads((panel / "panel.json").read_text())
    if trial["name"] != "office-correction":
        raise ValueError("Expected the office interruption fixture")
    path = panel / (trial["name"] + ".wav")
    pcm = read_pcm(path)
    onset = trial["question_ranges"][1][0]
    offsets = list(range(0, FRAME, FRAME // 12))
    clips = [
        np.pad(pcm, (offset, (-len(pcm) - offset) % FRAME)).reshape(-1, FRAME)
        for offset in offsets
    ]
    limits = [endpoint(x, onset + off) for x, off in zip(clips, offsets, strict=True)]
    if any(x is None for x in limits):
        raise ValueError("Incomplete correction endpoint")
    data = (
        pad_sequence([torch.from_numpy(x) for x in clips], batch_first=True).to(
            device, dtype=torch.float32
        )
        / 32768
    )
    codec = MimiCodec(device, weights=CODEC)
    codes = []
    with codec.model.streaming(len(clips)):
        for i in range(data.size(1)):
            codes.append(codec.model.encode(data[:, i : i + 1]))
    hidden = features(codec, torch.cat(codes, -1))
    cut = [h[a:b] for h, (a, b) in zip(hidden, limits, strict=True)]
    lengths = torch.tensor([len(x) for x in cut], device=device)
    x = pad_sequence(cut, batch_first=True)
    result = {}
    for name, weights in checkpoints:
        model = AcousticPolicy().eval().to(device)
        model.load_state_dict(
            torch.load(weights, weights_only=True, map_location="cpu")
        )
        indices = torch.stack([p.argmax(-1) for p in model(x, lengths)], -1).tolist()
        requests = [[SERVICES[a], DAYS[b], FIELDS[c]] for a, b, c in indices]
        result[name] = {
            "listener_sha256": file_hash(weights),
            "correct": requests.count(["office", "Tuesday", "room"]),
            "requests": requests,
        }
    write_json(
        out,
        {
            "split": "development",
            "fixture_sha256": file_hash(path),
            "target": "Tuesday office room",
            "offsets_samples": offsets,
            "trials": len(offsets),
            "distinct_corrections": 1,
            "endpoints": [list(v) for v in limits],
            "listeners": result,
        },
    )
    print({k: v["correct"] for k, v in result.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--listener", nargs=2, action="append", metavar=("NAME", "FILE"), required=True
    )
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    compare(a.panel, [(k, Path(v)) for k, v in a.listener], a.out, a.device)
