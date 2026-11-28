"""Check whether status alignment improves fact ranking at a matched calibration abstention rate."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import FIELDS, ROOT, write_json
from .evidence import SpanPolicy, collate
from .listener_review import read
from .status_alignment_data import DESIGN


@torch.inference_mode()
def rank(reader, bank, device, *, rivals=None):
    model = (
        SpanPolicy.from_bundle(
            torch.load(reader, weights_only=True, map_location="cpu")
        )
        .to(device)
        .eval()
    )
    rows = []
    for j, item in enumerate(bank):
        x, g, labels, day, field = collate([item], device)
        state = model.publish(x, g)
        predictions = [
            model(state, day[:, i : i + 1], field[:, i : i + 1])
            for i in range(day.size(1))
        ]
        sent, left, right = (
            torch.cat(parts, dim=1) for parts in zip(*predictions, strict=True)
        )
        best, group = sent[0, :, 1:].max(-1)
        margins = (best - sent[0, :, 0]).tolist()
        if rivals is not None:
            # Both columns belong to the same passage. The other edition supplies
            # only the scorer's index for the competing version of this rule.
            indices = torch.stack([labels[0, :, 0], rivals[j].to(device)], dim=-1) + 1
            pair = sent[0].gather(-1, indices)
            wins = (pair[:, 0] > pair[:, 1]).tolist()
        same = g == group[:, None]
        a = left[0].masked_fill(~same, -1e4).argmax(-1)
        pos = torch.arange(x.size(1), device=device)
        b = (
            right[0]
            .masked_fill(~(same & (pos >= a[:, None]) & (pos <= a[:, None] + 9)), -1e4)
            .argmax(-1)
        )
        for i, (target, selected, l, r) in enumerate(
            zip(labels[0].tolist(), group.tolist(), a.tolist(), b.tolist(), strict=True)
        ):
            rows.append(
                {
                    "key": (item["episode"], i),
                    "revision": item["revision"],
                    "supported": target[0] >= 0,
                    "exact": target == [selected, l, r],
                    "obsolete": bool(item["stale"][selected]),
                    "margin": margins[i],
                    "span": [item["offsets"][l][0], item["offsets"][r][1]],
                    **({"ordered": wins[i]} if rivals is not None else {}),
                }
            )
    return rows


def summarize(rows, bias):
    counts = defaultdict(Counter)
    pairs = defaultdict(list)
    for r in rows:
        kind = "supported" if r["supported"] else "missing"
        refuse = r["margin"] <= bias
        outcome = (
            "abstained" if refuse else "obsolete" if r["obsolete"] else "other_span"
        )
        correct = (not refuse and r["exact"]) if r["supported"] else refuse
        counts[kind]["total"] += 1
        counts[kind]["correct" if correct else outcome] += 1
        pairs[kind, r["key"]].append(correct)
    for (kind, _), ok in pairs.items():
        if len(ok) != 2:
            raise ValueError("Missing one edition")
        counts[kind]["pairs"] += 1
        counts[kind]["both_correct"] += all(ok)
    return counts


def compare(run, trained, device):
    prior = Path(
        read(ROOT / "results/reader-rehearsal-development.json")["selection"]["path"]
    )
    if file_hash(prior) != read(DESIGN)["parent_sha256"]:
        raise ValueError("Unexpected comparator")
    measurements = {}
    hashes = {}
    for part in ("calibration", "confirmation"):
        path = run / (part + ".pt")
        cache = torch.load(path, weights_only=True)
        if cache["provenance"]["part"] != part or cache["provenance"][
            "design"
        ] != file_hash(DESIGN):
            raise ValueError("Unexpected roster")
        hashes[part] = file_hash(path)
        measurements[part] = {
            arm: rank(weight, cache["rows"], device)
            for arm, weight in (("rehearsal", prior), ("aligned", trained))
        }
    cal = measurements["calibration"]
    matched = sum(r["margin"] <= 0 and not r["supported"] for r in cal["rehearsal"])
    margins = sorted(r["margin"] for r in cal["aligned"] if not r["supported"])
    if not 0 < matched < len(margins):
        raise ValueError(
            "Reference abstention rate must be interior for this diagnostic"
        )
    bias = (margins[matched - 1] + margins[matched]) / 2
    confirmation = measurements["confirmation"]
    traces = read(run / "diagnostic-decisions.json")
    for arm, rows in confirmation.items():
        if any(
            (None if r["margin"] <= 0 else r["span"]) != t["selected_span"]
            or r["key"] != (t["episode"], t["day"] * len(FIELDS) + t["field"])
            or r["revision"] != t["revision"]
            for r, t in zip(rows, traces[arm], strict=True)
        ):
            raise ValueError("Zero-bias decisions disagree with the original extractor")
    write_json(
        ROOT / "results/status-alignment-abstention.json",
        {
            "scope": "Text-side diagnostic after the protected calibration rule retained the parent. Both readers receive the intended weekday and field. Bias adds one scalar to the null logit. It is estimated only from the calibration passages. Forced rank always selects a written span.",
            "parent_sha256": file_hash(prior),
            "trained_sha256": file_hash(trained),
            "trace_sha256": file_hash(run / "diagnostic-decisions.json"),
            "bank_sha256": hashes,
            "matched_null_bias": bias,
            "calibration_missing": {
                "total": len(margins),
                "reference_null": matched,
                "aligned_null": sum(m <= 0 for m in margins),
                "adjusted_null": sum(m <= bias for m in margins),
            },
            "confirmation": {
                "rehearsal": summarize(confirmation["rehearsal"], 0),
                "aligned": summarize(confirmation["aligned"], 0),
                "aligned_calibrated": summarize(confirmation["aligned"], bias),
            },
            "forced_rank_supported": {
                arm: summarize(rows, float("-inf"))["supported"]
                for arm, rows in confirmation.items()
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    audio = read(ROOT / "results/status-alignment-audio.json")
    step = audio["diagnostic_calibration"]["step"]
    trained = a.run / "training" / f"reader-{step:06d}.pt"
    if file_hash(trained) != audio["aligned_reader_sha256"]:
        raise ValueError("Expected the trained diagnostic checkpoint")
    compare(a.run, trained, a.device)
