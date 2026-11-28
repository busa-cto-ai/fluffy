"""Create passage pairs with independent facts, sentence status and missing fields."""

import argparse
import json
import random
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import ROOT, SERVICES, partition, schedule
from .evidence import TextWorker, label_bank
from .passage_context import VALUE, render, status_pair, translate

DESIGN = ROOT / "data/reasoning-reader.json"
LANGUAGE = ROOT / "data/passage-status-language.json"
BASE = Path("models/weights/receptionist-candidate-05")


def passages(part):
    spec = json.loads(DESIGN.read_text())
    vocabulary = json.loads(LANGUAGE.read_text())
    split = "development" if part == "fresh_development" else "train"
    for i in range(spec[part]["episodes"]):
        ep = spec[part]["first_episode"] + i
        site = ep % len(SERVICES)
        rng = random.Random(f"reasoning-reader/{ep}")
        regime = i % 8
        omission = i % 2 == 0
        base, keys = schedule(split, ep, 1, site, omit_exception_field=omission)
        if part == "fit":
            markers = (
                rng.choice(
                    vocabulary["current"] + [p[0] for p in spec["extra_fit_markers"]]
                ),
                rng.choice(
                    vocabulary["obsolete"] + [p[1] for p in spec["extra_fit_markers"]]
                ),
            )
        else:
            markers = rng.choice(
                spec[
                    "calibration_markers" if part == "calibration" else "fresh_markers"
                ]
            )
        if regime < 6:
            arms = status_pair(
                split, ep, base, keys, markers=markers, suffix=bool((i // 8 + i) % 2)
            )
            family = "revision"
        elif regime == 6:
            pos = ("middle", "absent", "last", "first")[(i // 8) % 4]
            text, shift = render(split, ep, base, rng.randint(2, 10), pos)
            stale = (
                [(0, len(text))]
                if shift is None
                else [(0, shift), (shift + len(base), len(text))]
            )
            arms = [(text, {k: translate(v, shift) for k, v in keys.items()}, stale)]
            family = "archive"
        else:
            arms = [(base, keys, [])]
            family = "ordinary"
        for revision, (text, gold, stale) in enumerate(arms):
            if any(partition(v) != split for v in VALUE.findall(text)):
                raise ValueError(
                    "A handbook contains a value outside its assigned split"
                )
            yield (
                ep,
                revision,
                family,
                f"{SERVICES[site].capitalize()} visitor schedule",
                text,
                gold,
                stale,
            )


def cache(directory, part, device):
    dest = directory / f"{part}.pt"
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    provenance = {
        "design": file_hash(DESIGN),
        "language": file_hash(LANGUAGE),
        "part": part,
        "generator": file_hash(Path(__file__)),
        "schedule": file_hash(ROOT / "code/corpus.py"),
        "status": file_hash(ROOT / "code/passage_context.py"),
        "encoder": file_hash(BASE / "modernbert/model.safetensors"),
        "tokenizer": file_hash(BASE / "modernbert/tokenizer.json"),
    }
    if dest.exists():
        if torch.load(dest, weights_only=True)["provenance"] != provenance:
            raise ValueError(f"Incompatible cached passages in {dest}")
        return
    rows = []
    for ep, version, family, title, text, gold, stale in passages(part):
        x, groups, offsets = worker.encode(text, title=title)
        row = label_bank(text, gold, x, groups, offsets)
        starts = [
            offsets[i][0]
            for i in range(len(groups))
            if i == 0 or groups[i] != groups[i - 1]
        ]
        row.update(
            episode=ep,
            revision=version,
            family=family,
            stale=torch.tensor([any(a <= p < b for a, b in stale) for p in starts]),
        )
        rows.append(row)
    directory.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    torch.save({"provenance": provenance, "rows": rows}, tmp)
    tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument(
        "--parts",
        nargs="+",
        choices=("fit", "calibration", "fresh_development"),
        default=["fit", "calibration"],
    )
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    for part in args.parts:
        cache(args.directory, part, args.device)
