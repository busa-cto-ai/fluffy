"""Audit the paired caller traces and separate abstention, incorrect source, and voice errors."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from src.admission import file_hash

from .carrier_errors import value_words
from .corpus import ROOT, write_json
from .governing_clock_words import normalize_clock
from .listener_review import read
from .measure import abstains
from .service_fit import FRESH_SHA
from .voice import read_pcm


def column(r):
    return r["view"], r["document"], r["day"], r["field"]


def audit(
    run,
    arms,
    *,
    study="service-entailment",
    manifest_sha=FRESH_SHA,
    separate_views=False,
):
    primary, checks, pcm_by_plan, clips = None, None, {}, Counter()
    summaries = {}
    for name in arms:
        meta = read(ROOT / f"results/{study}-calls-{name}.json")
        path = run / "calls" / name / "turns.json"
        if file_hash(path) != meta["traces"] or meta["confirmation"] != manifest_sha:
            raise ValueError("Call report and trials disagree")
        fixed = {k: v for k, v in meta["weights"].items() if k != "reader"}
        rows = read(path)
        matches = [
            (column(r), r["input"], r["expected"], r["source"], r["version"], r["span"])
            for r in rows
        ]
        if primary is None:
            primary, checks = matches, fixed
        if matches != primary or checks != fixed:
            raise ValueError("Matched calls or frozen checkpoints changed")
        groups = {}
        durations = []
        for r in rows:
            part = "external" if r["view"] == "public-access" else "role-edits"
            group = groups.setdefault(r["view"] if separate_views else part, Counter())
            p = path.parent / r["wav"]
            if file_hash(p) != r["sha256"]:
                raise ValueError("Unexpected caller response")
            (ev,) = [e for e in r["events"] if e["kind"] == "grounded"]
            durations.append(ev["read_to_decision_ms"])
            supported = r["value"] is not None
            exact = ev["evidence"] == r["span"]
            planned = ev["label"] == r["expected"]
            number = bool(value_words(normalize_clock(r["heard"])))
            group.update(
                supported=supported,
                joint_supported=supported and r["joint"],
                exact_supported=supported and exact,
                unsupported=not supported,
                joint_unsupported=not supported and r["joint"],
                numeric_unsupported=not supported and number,
                planned_supported=supported and planned,
                wrong_voice_value=supported
                and planned
                and value_words(normalize_clock(r["heard"]))
                != value_words(r["expected"]),
                uttered_abstention=not supported and abstains(r["heard"]),
            )
            pcm = read_pcm(p)
            active = np.flatnonzero(pcm)
            if not len(active):
                raise ValueError("Empty rendered response")
            digest = hashlib.sha256(
                pcm[active[0] : active[-1] + 1].tobytes()
            ).hexdigest()
            pcm_by_plan.setdefault(ev["label"], set()).add(digest)
            clips[ev["label"]] += 1
        summaries[name] = {
            "scores": groups,
            "read_to_decision_ms": {
                "median": median(durations),
                "p95": float(np.quantile(durations, 0.95)),
                "max": max(durations),
            },
        }
    write_json(
        ROOT / f"results/{study}-calls.json",
        {
            "confirmation": manifest_sha,
            "frozen_components": checks,
            "distinct_input_recordings": len({r[1] for r in primary}),
            "arms": summaries,
            "audited_utterances": sum(clips.values()),
            "distinct_plans": len(clips),
            "repeated_plans": sum(n > 1 for n in clips.values()),
            "plans_with_multiple_active_pcm_digests": sum(
                len(v) > 1 for v in pcm_by_plan.values()
            ),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument(
        "arms", nargs="*", default=["pointer", "zero", "context-37", "nli-37"]
    )
    a = p.parse_args()
    audit(a.run, a.arms)
