"""Collect the actual streaming Mimi features presented to a listener on a second turn."""

import argparse
import json
import random

import numpy as np
import torch

from experiments.phase_b.b2_duplex.code.listener import QUIET_TICKS, RMS_GATE, features
from src.admission import file_hash
from src.codec import FRAME, RATE, MimiCodec

from .admission import verify_rows
from .corpus import WORK, write_json
from .voice import CODEC, read_pcm


def endpoint(frames, onset):
    # Match the live two-frame pre-roll and four quiet ticks. Reject split turns.
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)) / 32768
    positions = np.flatnonzero(
        (rms >= RMS_GATE) & (np.arange(len(rms)) >= onset // FRAME)
    )
    if not len(positions) or (np.diff(positions) > QUIET_TICKS).any():
        return None
    begin, end = max(0, int(positions[0]) - 2), int(positions[-1]) + QUIET_TICKS + 1
    if end > len(rms):
        return None
    return begin, end


def trimmed(path):
    pcm = read_pcm(path)
    active = np.flatnonzero(np.abs(pcm.astype(np.int32)) > 128)
    if not len(active):
        raise ValueError(f"Empty caller recording: {path}")
    return pcm[max(0, active[0] - 120) : active[-1] + 121]


@torch.inference_mode()
def build(split, device, batch_size):
    if split not in ("train", "train-extra", "development"):
        raise ValueError("Use training or development recordings for adaptation")
    root = WORK / "callers" / split
    rows = json.loads((root / "manifest.json").read_text())
    verify_rows(split, "input", rows)
    speech = [trimmed(root / r["wav"]) for r in rows]
    codec = MimiCodec(device, weights=CODEC)
    tracks, labels, metadata = [], [], []
    excluded = []
    for variant in range(3):
        rng = random.Random(f"receptionist-second-turn-v1/{split}/{variant}")
        pairs = []
        indices = rng.sample(range(len(rows)), len(rows))
        # A rotation pairs every target with a different recording exactly once.
        for i, j in zip(indices, indices[1:] + indices[:1], strict=True):
            prior, target = speech[j], speech[i]
            lead = FRAME * 3 + rng.randrange(FRAME)
            gap = rng.randrange(RATE // 2, 2 * RATE)
            onset = lead + len(prior) + gap
            length = onset + len(target) + (QUIET_TICKS + 3) * FRAME
            signal = np.zeros(((length + FRAME - 1) // FRAME) * FRAME, dtype=np.int16)
            signal[lead : lead + len(prior)] = prior
            signal[onset : onset + len(target)] = target
            frames = signal.reshape(-1, FRAME)
            limits = endpoint(frames, onset)
            if limits is None:
                excluded.append([rows[i]["id"], variant])
                continue
            pairs.append((i, j, frames, limits, onset % FRAME))
        for k in range(0, len(pairs), batch_size):
            batch = pairs[k : k + batch_size]
            n = max(len(b[2]) for b in batch)
            signal = np.zeros((len(batch), n, FRAME), dtype=np.int16)
            for ix, (_, _, x, _, _) in enumerate(batch):
                signal[ix, : len(x)] = x
            pcm = torch.from_numpy(signal).to(device, dtype=torch.float32) / 32768
            codes = []
            with codec.model.streaming(len(batch)):
                for tick in range(n):
                    codes.append(codec.model.encode(pcm[:, tick : tick + 1]))
            hidden = features(codec, torch.cat(codes, dim=-1)).float().cpu()
            for ix, (i, j, _, (a, b), phase) in enumerate(batch):
                tracks.append(hidden[ix, a:b].clone())
                labels.append([rows[i][x] for x in ("site", "day", "field")])
                metadata.append(
                    {
                        "id": rows[i]["id"],
                        "prior": rows[j]["id"],
                        "variant": variant,
                        "phase": phase,
                    }
                )
    dest = root / "second-turn.pt"
    tmp = dest.with_suffix(".tmp")
    torch.save(
        {
            "tracks": tracks,
            "labels": torch.tensor(labels),
            "examples": metadata,
            "excluded": excluded,
            "manifest": file_hash(root / "manifest.json"),
            "codec": file_hash(CODEC),
        },
        tmp,
    )
    tmp.replace(dest)
    write_json(
        root / "second-turn.json",
        {
            "split": split,
            "distinct_questions": len(rows),
            "variants": 3,
            "included": len(labels),
            "excluded": excluded,
            "sha256": file_hash(dest),
        },
    )
    print(
        split,
        len(labels),
        "complete turns;",
        len(excluded),
        "split or missing",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("train", "train-extra", "development"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=16)
    a = p.parse_args()
    build(a.split, a.device, a.batch_size)
