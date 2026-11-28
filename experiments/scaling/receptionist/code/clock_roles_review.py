"""Estimate paired curriculum effects by resampling complete development books."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.admission import file_hash

from .clock_roles_fit import ARMS
from .corpus import ROOT, write_json
from .governing_clock_words import normalize_clock
from .listener_review import read
from .measure import tokens
from .voice_text import UNKNOWN


def effects(rows):
    scores = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["panel"] != "new-role-pairs":
            continue
        for arm in ARMS:
            predicted = r["predicted"][arm]
            unsupported = [
                p for p, g in zip(predicted, r["gold"], strict=True) if g is None
            ]
            scores[r["book"]][arm].append(
                (
                    predicted == r["gold"],
                    sum(p is not None for p in unsupported),
                    len(unsupported),
                )
            )
    if any(len(c[arm]) != 8 for c in scores.values() for arm in ARMS):
        raise ValueError("Expected eight matched editions per book")
    # The same draw is used for every arm. Every selected book carries all its editions and fields.
    counts = np.asarray(
        [[np.sum(c[arm], axis=0) for arm in ARMS] for c in scores.values()]
    )
    rng = np.random.default_rng(79640)
    samples = counts[rng.integers(len(counts), size=(5000, len(counts)))].sum(axis=1)
    all_counts = np.concatenate((counts.sum(axis=0)[None], samples), axis=0)
    out = {}
    for metric, rate in (
        ("exact_edition", all_counts[:, :, 0] / (8 * len(counts))),
        ("returned_withdrawn", all_counts[:, :, 1] / all_counts[:, :, 2]),
    ):
        a, b, c, d = (
            rate[:, ARMS.index(k)]
            for k in ("narrow-repeat", "narrow-cross", "broad-repeat", "broad-cross")
        )
        values = {
            "broader_vocabulary": (c + d - a - b) / 2,
            "crossed_clock_roles": (b + d - a - c) / 2,
            "interaction": (d - c) - (b - a),
        }
        out[metric] = {}
        for k, delta in values.items():
            interval = np.quantile(100 * delta[1:], [0.025, 0.975])
            out[metric][k] = {
                "percentage_points": float(delta[0] * 100),
                "descriptive_95_percent": interval.tolist(),
            }
    return out


def rendered_plans(trials):
    tally = defaultdict(Counter)
    distinct = {}
    for trial in trials:
        (turn,) = trial["grounded"]
        label = turn["label"]
        key = (label, trial["audio"])
        exact = tokens(normalize_clock(trial["heard"])) == tokens(label)
        if key in distinct and distinct[key] != exact:
            raise ValueError("Identical audio received conflicting transcript scores")
        distinct[key] = exact
        tally["abstention" if label == UNKNOWN else "factual"].update(
            turns=1, exact=exact
        )
    return {
        "per_turn": tally,
        "distinct_plan_waveforms": len(distinct),
        "distinct_plans": len({label for label, _ in distinct}),
        "exact_distinct_plan_waveforms": sum(distinct.values()),
    }


def review(run):
    source = run / "decisions.json"
    written = ROOT / "results/clock-roles-written.json"
    if file_hash(source) != read(written)["decisions"]:
        raise ValueError("Written decisions changed")
    spoken = {}
    voice = {}
    for arm in ("start", "narrow-repeat", "broad-cross"):
        report = read(ROOT / f"results/clock-roles-calls-{arm}.json")
        counts = defaultdict(Counter)
        fresh_trials = []
        for book, digest in report["books"].items():
            path = run / "calls" / arm / book / "turns.json"
            if file_hash(path) != digest:
                raise ValueError("Spoken decisions changed")
            if not book.isdigit():
                continue
            trials = read(path)
            fresh_trials.extend(trials)
            for trial in trials:
                s = trial["score"]
                counts[trial["requested"]].update(
                    turns=1,
                    exact_transcript=s["exact_words"],
                    joint=s["joint"],
                    joint_exact_transcript=s["joint"] and s["exact_words"],
                )
        spoken[arm] = counts
        voice[arm] = {"office": rendered_plans(fresh_trials)}
        if arm in ("start", "broad-cross"):
            path = run / "branches" / arm / "turns.json"
            branch = read(ROOT / f"results/clock-roles-branches-{arm}.json")
            if file_hash(path) != branch["traces"]:
                raise ValueError("Branch audio records changed")
            voice[arm]["three_branches"] = rendered_plans(read(path))
    write_json(
        ROOT / "results/clock-roles-comparison.json",
        {
            "written": file_hash(written),
            "code": file_hash(Path(__file__)),
            "estimate": "paired book bootstrap, 5000 draws, one training seed",
            "fresh_written_effects": effects(read(source)),
            "fresh_spoken": spoken,
            "transcript_against_actual_plan": voice,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    a = p.parse_args()
    review(a.run)
