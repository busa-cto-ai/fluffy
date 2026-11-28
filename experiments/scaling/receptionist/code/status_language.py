"""Widen source-status wording and measure transfer to new labels and schedules."""

import argparse
import json
import random
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import torch

from src.admission import file_hash

from .applicability import examples, fit
from .corpus import ROOT, SERVICES, schedule, write_json
from .evidence import SpanPolicy, TextWorker
from .passage_context import status_pair

DESIGN = ROOT / "data/passage-status-language.json"


def extend(directory, previous, out, device):
    labels = json.loads(DESIGN.read_text())
    worker = TextWorker("modern", device, directory=directory / "modernbert")
    data = torch.load(previous, map_location="cpu", weights_only=True)
    for part, first, count in (("fit", 70000, 768), ("calibration", 80000, 96)):
        pieces = [data[part]]
        for i in range(count):
            ep = first + i
            site = ep % len(SERVICES)
            body, keys = schedule("train", ep, 1, site)
            rng = random.Random(f"status-language/{ep}")
            markers = (rng.choice(labels["current"]), rng.choice(labels["obsolete"]))
            for text, _, stale in status_pair(
                "train", ep, body, keys, markers=markers, suffix=bool(i % 2)
            ):
                pieces.append(
                    examples(
                        *worker.encode(
                            text,
                            title=f"{SERVICES[site].capitalize()} visitor schedule",
                        ),
                        stale,
                    )
                )
        data[part] = tuple(torch.cat(t) for t in zip(*pieces, strict=True))
    tmp = out.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(out)


@torch.inference_mode()
def transfer(directory, readers, out, device, *, crossed=False, decisions=False):
    design = json.loads(DESIGN.read_text())
    worker = TextWorker("modern", device, directory=directory / "modernbert")
    models = {
        str(p): SpanPolicy.from_bundle(
            torch.load(p, map_location="cpu", weights_only=True)
        )
        .eval()
        .to(device)
        for p in readers
    }
    rows = []
    baseline = next(
        (name for name, model in models.items() if model.superseded is None), None
    )
    if baseline is None:
        raise ValueError(
            "Include the original span reader for the gold-scope diagnostic"
        )
    oracle = "gold sentence status"
    if crossed:
        assignments = product(range(24), range(3), (False, True))
    else:
        assignments = ((i, i % 3, bool((i // 3) % 2)) for i in range(24))
    for i, marker_index, suffix in assignments:
        ep = 60000 + i
        site = i % 3
        markers = design["transfer"][marker_index]
        body, keys = schedule("development", ep, 1, site)
        results = defaultdict(list)
        selections = defaultdict(list)
        for text, gold, stale in status_pair(
            "development", ep, body, keys, markers=markers, suffix=suffix
        ):
            x, g, offsets = worker.encode(
                text, title=f"{SERVICES[site].capitalize()} visitor schedule"
            )
            banks = {
                name: model.publish(x.float().to(device)[None], g.to(device)[None])
                for name, model in models.items()
            }
            if crossed:
                # Give the original reader perfect scope labels while preserving its token vectors.
                _, obsolete = examples(x, g, offsets, stale)
                sk, left, right, valid, groups = banks[baseline]
                banks[oracle] = (
                    sk,
                    left,
                    right,
                    valid & ~obsolete.to(device)[None],
                    groups,
                )
            for name, bank in banks.items():
                model = models[baseline if name == oracle else name]
                for (d, f), key in gold.items():
                    found = model.extract(
                        bank,
                        torch.eye(5, device=device)[None, d : d + 1],
                        torch.eye(3, device=device)[None, f : f + 1],
                        text,
                        offsets,
                    )
                    expected = (
                        {"span": key["span"], "value": key["value"]} if key else None
                    )
                    results[name, d, f].append(found == expected)
                    if decisions:
                        selections[name, d, f].append(
                            {"extracted": found, "gold": expected}
                        )
        for (name, d, f), success in results.items():
            rows.append(
                {
                    "reader": name,
                    "episode": ep,
                    "markers": markers,
                    "position": "suffix" if suffix else "prefix",
                    "day": d,
                    "field": f,
                    "supported": bool(keys[d, f]),
                    "correct": success,
                    **({"selections": selections[name, d, f]} if decisions else {}),
                }
            )
    summary = {}
    for name in [*models, *([oracle] if crossed else [])]:
        counts = defaultdict(Counter)
        for row in rows:
            if row["reader"] != name:
                continue
            kind = "supported" if row["supported"] else "missing"
            for group in (
                kind,
                kind + "/" + row["position"],
                kind + "/" + row["markers"][0],
            ):
                counts[group]["pairs"] += 1
                counts[group]["both_exact"] += int(all(row["correct"]))
        summary[name] = {
            "sha256": file_hash(Path(baseline if name == oracle else name)),
            "pairs": counts,
        }
    trace = out.with_name(out.stem + "-traces.json")
    write_json(trace, rows)
    write_json(
        out,
        {
            "development_handbooks": 24,
            "crossed_all_wordings_and_positions": crossed,
            "split": "development",
            "mode": "known site/day/field; exact span or null on both revisions of the selected source",
            "design_sha256": file_hash(DESIGN),
            "trace_sha256": file_hash(trace),
            "readers": summary,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("extend", "fit", "transfer"))
    p.add_argument("directory", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--features", type=Path)
    p.add_argument("--readers", nargs="+", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--decisions",
        action="store_true",
        help="Retain extracted and gold values to audit the resulting spoken plans",
    )
    p.add_argument(
        "--crossed",
        action="store_true",
        help="Cross every held-out wording and placement with every handbook, including a gold-scope diagnostic",
    )
    a = p.parse_args()
    if a.command == "extend":
        extend(a.directory, a.features, a.out, a.device)
    elif a.command == "fit":
        fit(a.directory / "reader.pt", a.features, a.out, a.device, design=DESIGN)
    else:
        transfer(
            a.directory,
            a.readers,
            a.out,
            a.device,
            crossed=a.crossed,
            decisions=a.decisions,
        )
