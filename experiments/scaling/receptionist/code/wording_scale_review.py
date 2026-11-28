"""Score held-out written answers by handbook and verify the two training treatments."""

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from src.admission import file_hash

from .corpus import ROOT, write_json
from .listener_review import read
from .reasoning_review import fresh
from .wording_scale_data import DESIGN, manifest_row, passages


def shape(case, markers):
    _, _, group, site, text, targets, stale = case
    current, old = markers[group]
    neutral = text.replace(current, "[current]").replace(old, "[obsolete]")
    if "[current]" not in neutral or "[obsolete]" not in neutral:
        raise ValueError("Each edition must occur in the handbook")
    for key in targets.values():
        if key and text[slice(*key["span"])] != key["value"]:
            raise ValueError("A labeled answer differs from the written value")
    return (
        site,
        neutral,
        tuple(v["value"] if v else None for v in targets.values()),
        tuple(text[a:b].replace(old, "[obsolete]") for a, b in stale),
    )


def audit(run, cfg):
    inventories = {}
    for arm in ("narrow", "varied", "calibration", "development"):
        part = "fit" if arm in ("narrow", "varied") else arm
        bank = torch.load(run / (arm + ".pt"), weights_only=True, map_location="cpu")
        manifest = bank["manifest"]
        if [
            manifest_row(case)
            for case in passages(part, arm if part == "fit" else None)
        ] != manifest:
            raise ValueError("Cached text inventory does not reproduce")
        for record, entry in zip(bank["rows"], manifest, strict=True):
            if hashlib.sha256(record["body"].encode()).hexdigest() != entry[
                "sha256"
            ] or any(
                record[k] != entry[k] for k in ("episode", "revision", "marker_group")
            ):
                raise ValueError("Cached passage differs from its manifest")
        inventories[arm] = manifest
    ids = {k: {r["episode"] for r in v} for k, v in inventories.items()}
    if (
        ids["narrow"] != ids["varied"]
        or ids["narrow"] & (ids["calibration"] | ids["development"])
        or ids["calibration"] & ids["development"]
    ):
        raise ValueError("Handbook split overlap")
    counts = {k: Counter(r["marker_group"] for r in v) for k, v in inventories.items()}
    if any(
        len(counts[k]) != n or len(set(counts[k].values())) != 1
        for k, n in (
            ("narrow", 4),
            ("varied", 24),
            ("calibration", 4),
            ("development", 6),
        )
    ):
        raise ValueError("Wording treatments are incomplete")
    for a, b in zip(passages("fit", "narrow"), passages("fit", "varied"), strict=True):
        if a[:2] != b[:2] or shape(a, cfg["training_markers"]) != shape(
            b, cfg["training_markers"]
        ):
            raise ValueError(
                "Matched training examples differ beyond the edition descriptions"
            )
    dest = run / "handbooks.json"
    write_json(dest, inventories)
    return {
        "manifest": file_hash(dest),
        "pairs_per_family": {
            k: {i: n // 2 for i, n in vs.items()} for k, vs in counts.items()
        },
    }


def paired(trace, manifest):
    markers = {r["episode"]: r["marker_group"] for r in manifest}
    counts = {}
    for name, rows in trace.items():
        groups = defaultdict(dict)
        for r in rows:
            key = (r["episode"], r["day"], r["field"])
            if r["revision"] in groups[key]:
                raise ValueError("Duplicate revision per request")
            groups[key][r["revision"]] = r
        by_book = defaultdict(Counter)
        for (ep, _, _), revs in groups.items():
            first, second = revs[0], revs[1]
            supported = first["expected_span"] is not None
            if supported != (second["expected_span"] is not None):
                raise ValueError("Request support changed across editions")
            kind = "supported" if supported else "missing"
            exact = all(r["selected_span"] == r["expected_span"] for r in revs.values())
            by_book[ep][kind + "_pairs"] += 1
            by_book[ep][kind + "_both_exact"] += exact
        if by_book.keys() != markers.keys() or len(rows) != 30 * len(markers):
            raise ValueError("Incomplete set of weekday and field requests")
        counts[name] = by_book
    result = {k: dict(sum(v.values(), Counter())) for k, v in counts.items()}
    # Resample whole books within each fixed wording family and keep arms paired.
    episodes = sorted(markers)
    families = sorted(set(markers.values()))
    rng = np.random.default_rng(59061)
    strata = [
        [i for i, ep in enumerate(episodes) if markers[ep] == m] for m in families
    ]
    draws = np.concatenate(
        [rng.choice(group, size=(4000, len(group))) for group in strata], axis=1
    )
    denominator = np.array(
        [counts["original"][ep]["supported_pairs"] for ep in episodes]
    )
    estimates = {}
    for other in ("original", "narrow"):
        diff = np.array(
            [
                counts["varied"][ep]["supported_both_exact"]
                - counts[other][ep]["supported_both_exact"]
                for ep in episodes
            ]
        )
        lo, hi = np.quantile(
            100 * diff[draws].sum(1) / denominator[draws].sum(1), [0.025, 0.975]
        )
        estimates["varied_minus_" + other] = {
            "percentage_points": 100 * diff.sum() / denominator.sum(),
            "book_bootstrap_95_pp": [float(lo), float(hi)],
        }
    by_family = {
        k: [
            dict(sum((books[ep] for ep in episodes if markers[ep] == m), Counter()))
            for m in families
        ]
        for k, books in counts.items()
    }
    return result, estimates, by_family


def review(run, device):
    cfg = read(DESIGN)
    start = Path(cfg["reader"])
    weights = {
        "original": start,
        **{k: run / k / "reader.pt" for k in ("narrow", "varied")},
    }
    if file_hash(start) != cfg["reader_sha256"]:
        raise ValueError("Unexpected reference reader")
    curves = {k: read(run / k / "curve.json") for k in ("narrow", "varied")}
    for k, v in curves.items():
        ckpt = torch.load(weights[k], map_location="cpu", weights_only=True)
        if (
            ckpt["wording_scale"] != v["provenance"]
            or v["provenance"]["design"] != file_hash(DESIGN)
            or v["history"][-1]["step"] != cfg["steps"]
        ):
            raise ValueError("Unexpected training endpoint")
    inventory = audit(run, cfg)
    dest = run / "development-traces.json"
    evaluation = fresh(dest, run / "development.pt", DESIGN, weights, device)
    result, intervals, families = paired(
        read(dest), read(run / "handbooks.json")["development"]
    )
    write_json(
        ROOT / "results/wording-scale-development.json",
        {
            "design": file_hash(DESIGN),
            "scorer": file_hash(Path(__file__)),
            "weights": {k: file_hash(p) for k, p in weights.items()},
            "scope": "One training seed, six fixed development wording pairs and 144 synthetic handbooks. Exact character spans require correct extraction under both swaps. The written panel supplies the request slots.",
            "inventory": inventory,
            "training": curves,
            "development": result,
            "paired_differences": intervals,
            "by_wording": families,
            "extraction": evaluation,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    review(a.run, a.device)
