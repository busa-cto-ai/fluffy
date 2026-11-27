"""Paired accuracy and crossed-family resampling. One question recording appears in many trials."""

import json
from collections import Counter

import numpy as np

from .common import ROOT, SEEDS, WORK, dump, questions


def summarize():
    rows = list(
        map(json.loads, (WORK / "reader-trials.jsonl").read_text().splitlines())
    )
    costs = json.loads((ROOT / "results/reader-cost.json").read_text())
    counts = Counter()
    for r in rows:
        for output in ("spoken", "oracle"):
            counts[r["mode"], r["seed"], r["kind"], output] += (
                r[output] == r["expected"]
            )
        counts[r["mode"], r["seed"], r["kind"], "total"] += 1
    scores = []
    for mode in ("token", "pooled"):
        for seed in SEEDS:
            for kind in ("competing", "single", "unrelated"):
                scores.append(
                    dict(
                        mode=mode,
                        seed=seed,
                        kind=kind,
                        **{
                            s: counts[mode, seed, kind, s]
                            for s in ("spoken", "oracle", "total")
                        },
                    )
                )
    qmap = {q["id"]: q for q in questions("test")}
    # Within a cell, retain both roles and all four assignment/order interventions.
    gain = np.zeros((len(SEEDS), 2, 6, 6))
    denom = np.zeros_like(gain)
    for r in rows:
        if r["kind"] != "competing":
            continue
        q = qmap[r["q"]]
        index = (
            SEEDS.index(r["seed"]),
            ("awb", "slt").index(q["voice"]),
            q["family"],
            r["family"],
        )
        gain[index] += (1 if r["mode"] == "token" else -1) * (
            r["spoken"] == r["expected"]
        )
        denom[index] += r["mode"] == "token"
    assert np.all(denom == 8)
    gain /= denom
    rng = np.random.default_rng(702)
    boot = [
        gain[np.ix_(*(rng.integers(0, n, n) for n in gain.shape))].mean()
        for _ in range(5000)
    ]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    per_seed = gain.mean(axis=(1, 2, 3))
    fast = max(c["cached_read_ms"]["p99"] for c in costs if c["mode"] == "token") < 8
    promoted = bool(
        (per_seed > 0).all()
        and (gain.mean(axis=(0, 1, 3)) > 0).all()
        and (gain.mean(axis=(0, 1, 2)) > 0).all()
        and lo > 0
        and fast
    )
    summary = {
        "scores": scores,
        "paired_gain": float(gain.mean()),
        "seed_gains": per_seed.tolist(),
        "crossed_bootstrap_95": [lo, hi],
        "bootstrap_replications": len(boot),
        "equivalent_within_5pp": bool(lo >= -0.05 and hi <= 0.05),
        "mean_gain_by_question_family": gain.mean(axis=(0, 1, 3)).tolist(),
        "mean_gain_by_passage_family": gain.mean(axis=(0, 1, 2)).tolist(),
        "promoted": promoted,
        "b4_reader": "token" if promoted else "pooled",
        "b4_seed": 17,
    }
    dump(ROOT / "results/reader-score.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "scores"}, indent=2))


if __name__ == "__main__":
    summarize()
