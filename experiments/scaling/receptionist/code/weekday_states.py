"""Freeze the streaming Mimi and causal listener states used by the weekday readout."""

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from experiments.phase_b.b2_duplex.code.listener import QUIET_TICKS, RMS_GATE, features
from src.admission import file_hash
from src.codec import FRAME, MimiCodec

from .admission import verify_rows
from .callers import AcousticPolicy
from .corpus import WORK
from .listener_review import read
from .proposal_data import CALLERS
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .voice import CODEC, read_pcm
from .weekday_speakers import DESIGN, SPLITS

PARTS = ("retention", "rehearsal", "diagnostic", "fresh", "calibration", "fit")


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def turns(signal):
    voiced = np.flatnonzero(
        np.sqrt(np.square(signal.astype(np.float64)).mean(1)) / 32768 >= RMS_GATE
    )
    if not len(voiced):
        raise ValueError("No speech in caller WAV")
    segments = np.split(voiced, np.flatnonzero(np.diff(voiced) > QUIET_TICKS) + 1)
    limits = [(max(0, int(s[0]) - 2), int(s[-1]) + QUIET_TICKS + 1) for s in segments]
    if limits[-1][1] > len(signal) or max(b - a for a, b in limits) > 192:
        raise ValueError("Incomplete or oversized caller turn")
    return limits


@torch.inference_mode()
def summarize(tracks, model, device):
    states = []
    for start in range(0, len(tracks), 24):
        batch = tracks[start : start + 24]
        x = pad_sequence(batch, batch_first=True).to(device)
        h = model.states(x).cpu()
        states.extend(
            v[: len(track)].clone() for v, track in zip(h, batch, strict=True)
        )
    return states


@torch.inference_mode()
def caller_tracks(root, rows, codec, device, batch_size):
    tracks, counts = [], []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        signals, limits = [], []
        for r in batch:
            pcm = read_pcm(root / r["wav"])
            frames = np.pad(pcm, (0, (-len(pcm)) % FRAME)).reshape(-1, FRAME)
            segments = turns(frames)
            counts.append(len(segments))
            signals.append(torch.from_numpy(frames.astype(np.float32) / 32768))
            limits.append(segments[-1])
        pcm = pad_sequence(signals, batch_first=True).to(device)
        codes = []
        with codec.model.streaming(len(batch)):
            for frame in pcm.unbind(1):
                codes.append(codec.model.encode(frame[:, None]))
        h = features(codec, torch.cat(codes, -1)).float().cpu()
        tracks.extend(row[a:b].clone() for (a, b), row in zip(limits, h, strict=True))
    return tracks, counts


def previous_inputs(part):
    parts = ("development",) if part == "retention" else ("train", "train-extra")
    return [
        WORK / "callers" / split / file
        for split in parts
        for file in ("features.pt", "second-turn.pt")
    ]


def build(run, parts, device):
    parent = BASE / "listener.pt"
    if file_hash(parent) != read(DESIGN)["listener_sha256"]:
        raise ValueError("Wrong starting listener")
    model = AcousticPolicy().eval().to(device)
    model.load_state_dict(load(parent))
    codec = None
    for part in parts:
        dest = run / (part + ".pt")
        provenance = {
            "recipe": file_hash(Path(__file__)),
            "codec": file_hash(CODEC),
            "parent": file_hash(parent),
        }
        if part in ("retention", "rehearsal"):
            inputs = previous_inputs(part)
            provenance["sources"] = {str(p): file_hash(p) for p in inputs}
        else:
            split = CALLERS if part == "diagnostic" else SPLITS[part]
            root = WORK / "callers" / split
            manifest = root / "manifest.json"
            rows = read(manifest)
            verify_rows(split, "input", rows)
            provenance["manifest"] = file_hash(manifest)
        if dest.exists():
            if load(dest)["provenance"] != provenance:
                raise ValueError("Cached acoustic features changed")
            continue
        if part in ("retention", "rehearsal"):
            states, metadata = [], []
            for path in inputs:
                bank = load(path)
                manifest = path.parent / "manifest.json"
                if file_hash(manifest) != bank["manifest"] or (
                    "codec" in bank and bank["codec"] != file_hash(CODEC)
                ):
                    raise ValueError("Old-track provenance mismatch")
                rows_by_id = {r["id"]: r for r in read(manifest)}
                names = (
                    [r["id"] for r in bank["examples"]]
                    if "examples" in bank
                    else list(rows_by_id)
                )
                for name, labels in zip(names, bank["labels"].tolist(), strict=True):
                    r = rows_by_id[name]
                    if labels != [r[k] for k in ("site", "day", "field")]:
                        raise ValueError("Changed rehearsal supervision")
                    metadata.append({**r, "condition": path.stem})
                states.extend(summarize(bank["tracks"], model, device))
        else:
            if codec is None:
                codec = MimiCodec(device, weights=CODEC)
            batch_size = 1 if part in ("diagnostic", "fresh") else 12
            tracks, counts = caller_tracks(root, rows, codec, device, batch_size)
            states = summarize(tracks, model, device)
            metadata = [{**r, "turns": n} for r, n in zip(rows, counts, strict=True)]
        atomic_save(
            {"provenance": provenance, "states": states, "rows": metadata}, dest
        )
        print(part, len(states), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("parts", nargs="+", choices=PARTS)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(exist_ok=True, parents=True)
    with (a.run / "encode.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build(a.run, a.parts, a.device)
