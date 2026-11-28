"""Build additional training and independent confirmation handbooks for a balanced reader fit."""

import argparse
import json
import random
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import ROOT, SERVICES, partition, schedule
from .evidence import TextWorker, label_bank
from .passage_context import VALUE, render, status_pair, translate
from .reasoning_data import BASE

REHEARSAL = ROOT / "data/reader-rehearsal.json"


def training_markers(rng):
    actor = rng.choice(
        (
            "Reception",
            "The manager",
            "The visitor desk",
            "The service team",
            "The front office",
        )
    )
    noun = rng.choice(("schedule", "notice", "entry", "rule", "arrangement"))
    verb = rng.choice(("uses", "follows", "applies", "honors", "relies on"))
    current, old = rng.choice(
        (
            (f"{actor} {verb} this {noun}", f"{actor} no longer {verb} this {noun}"),
            (f"This {noun} now applies", f"This {noun} previously applied"),
            (f"{actor} has approved this {noun}", f"{actor} cancelled this {noun}"),
            (
                f"Follow this {noun} for upcoming visits",
                f"This {noun} concerns earlier visits only",
            ),
            (
                f"This {noun} supersedes an earlier one",
                f"This {noun} was superseded by a newer one",
            ),
            (f"This {noun} remains in effect", f"This {noun} is no longer in effect"),
        )
    )
    return current, old


def cache(run, part, device):
    spec = json.loads(REHEARSAL.read_text())
    split = "development" if part == "confirmation" else "train"
    folder = run / "rehearsal-banks"
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / f"{part}.pt"
    provenance = {
        "design": file_hash(REHEARSAL),
        "generator": file_hash(Path(__file__)),
        "part": part,
        "encoder": file_hash(BASE / "modernbert/model.safetensors"),
        "tokenizer": file_hash(BASE / "modernbert/tokenizer.json"),
        "schedule": file_hash(ROOT / "code/corpus.py"),
        "status": file_hash(ROOT / "code/passage_context.py"),
    }
    if dest.exists():
        if torch.load(dest, weights_only=True)["provenance"] != provenance:
            raise ValueError("Unexpected rehearsal cache")
        return
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    rows = []
    for i in range(spec[part]["episodes"]):
        ep = spec[part]["start"] + i
        rng = random.Random(f"reader-rehearsal/{ep}")
        site = ep % len(SERVICES)
        family = ("revision", "ordinary", "archive", "revision")[i % 4]
        text, keys = schedule(
            split,
            ep,
            1,
            site,
            omit_exception_field=bool((i // 4) % 2) and family != "ordinary",
        )
        if family == "revision":
            markers = (
                training_markers(rng)
                if part == "fit"
                else rng.choice(spec[part + "_markers"])
            )
            arms = status_pair(
                split, ep, text, keys, markers=markers, suffix=bool((i // 4 + i) % 2)
            )
        elif family == "archive":
            pos = rng.choice(("first", "last", "middle", "absent"))
            body, shift = render(split, ep, text, rng.randint(2, 14), pos)
            bounds = (
                [(0, len(body))]
                if shift is None
                else [(0, shift), (shift + len(text), len(body))]
            )
            arms = [(body, {k: translate(v, shift) for k, v in keys.items()}, bounds)]
        else:
            arms = [(text, keys, [])]
        for revision, (body, gold, stale) in enumerate(arms):
            if any(partition(v) != split for v in VALUE.findall(body)):
                raise ValueError("Factual inventory leak")
            x, g, offsets = worker.encode(
                body, title=f"{SERVICES[site].capitalize()} visitor schedule"
            )
            row = label_bank(body, gold, x, g, offsets)
            starts = [
                a for j, (a, _) in enumerate(offsets) if j == 0 or g[j] != g[j - 1]
            ]
            row.update(
                episode=ep,
                revision=revision,
                family=family,
                stale=torch.tensor([any(a <= s < b for a, b in stale) for s in starts]),
            )
            rows.append(row)
    tmp = dest.with_suffix(".tmp")
    torch.save({"provenance": provenance, "rows": rows}, tmp)
    tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    for part in ("fit", "calibration", "confirmation"):
        cache(a.run, part, a.device)
