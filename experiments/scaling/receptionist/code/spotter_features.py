"""Cache the frozen per-frame Mimi projection seen by the causal weekday spotter."""

import argparse
import fcntl
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash
from src.codec import MimiCodec

from .admission import verify_rows
from .corpus import ROOT, WORK
from .listener_review import read
from .proposal_data import CALLERS
from .refine_voice import atomic_save
from .voice import CODEC
from .weekday_fit import parent_listener
from .weekday_speakers import SPLITS
from .weekday_states import caller_tracks, load, previous_inputs

DESIGN = ROOT / "data/weekday-spotter.json"
PARTS = ("fit", "rehearsal", "retention", "diagnostic", "position")


def project(tracks, parent, device):
    outputs = []
    for i in range(0, len(tracks), 32):
        batch = tracks[i : i + 32]
        x = pad_sequence(batch, batch_first=True).to(device)
        z = parent.input(x).cpu()
        outputs.extend(v[: len(t)].clone() for v, t in zip(z, batch, strict=True))
    return outputs


@torch.inference_mode()
def build(run, parts, device):
    cfg = read(DESIGN)
    if cfg["parent_sha256"] != file_hash(Path(cfg["parent"])):
        raise ValueError("Changed listener projection")
    parent = parent_listener().to(device)
    codec = None
    for part in parts:
        old = part in ("retention", "rehearsal")
        if old:
            inputs = previous_inputs(part)
        else:
            split = CALLERS if part == "diagnostic" else SPLITS[part]
            root = WORK / "callers" / split
            inputs = [root / "manifest.json"]
        sources = {
            "builder": file_hash(Path(__file__)),
            "codec": file_hash(CODEC),
            "parent": cfg["parent_sha256"],
            "inputs": {str(p): file_hash(p) for p in inputs},
        }
        dest = run / (part + ".pt")
        if dest.exists():
            if load(dest)["sources"] != sources:
                raise ValueError("Cached spotter inputs changed")
            continue
        states, metadata = [], []

        if old:
            for path in inputs:
                bank = load(path)
                manifest = path.parent / "manifest.json"
                rows = read(manifest)
                verify_rows(path.parent.name, "input", rows)
                if file_hash(manifest) != bank["manifest"] or bank.get(
                    "codec", file_hash(CODEC)
                ) != file_hash(CODEC):
                    raise ValueError("Unmatched archived tracks")
                keyed = {r["id"]: r for r in rows}
                if "examples" in bank:
                    rows = [keyed[v["id"]] for v in bank["examples"]]
                if bank["labels"].tolist() != [
                    [r[k] for k in ("site", "day", "field")] for r in rows
                ]:
                    raise ValueError("Archived supervision changed")
                if len(bank["tracks"]) != len(rows):
                    raise ValueError("Feature and label counts differ")
                states.extend(project(bank["tracks"], parent, device))
                metadata.extend({**r, "condition": path.stem} for r in rows)
        else:
            rows = read(inputs[0])
            verify_rows(split, "input", rows)
            if part == "fit":
                rows = [r for r in rows if "varied" in r["arms"]]
            if codec is None:
                codec = MimiCodec(device, weights=CODEC)
            tracks, counts = caller_tracks(
                root, rows, codec, device, 12 if part == "fit" else 1
            )
            states = project(tracks, parent, device)
            metadata = [{**r, "turns": n} for r, n in zip(rows, counts, strict=True)]
            if len(states) != len(metadata):
                raise ValueError("Feature and label counts differ")
        atomic_save({"states": states, "rows": metadata, "sources": sources}, dest)
        print(part, len(states), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("parts", nargs="+", choices=PARTS)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    with (a.run / "features.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build(a.run, a.parts, a.device)
