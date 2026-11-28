"""Separate field selection, evidence, audible values and timely decisions on matched calls."""

import argparse
import fcntl
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from src.admission import file_hash

from .corpus import ROOT, write_json
from .dispatch_rehearsal import ARMS
from .dispatch_review import recognition, spoken
from .listener_review import read
from .recorded_fields import inputs, outcome
from .scope_audit import digest_signal


def audit(run):
    results = {}
    voice_matches = {}
    for mode, grace in (
        ("always", 2),
        ("always", 8),
        ("scripted", 2),
        ("telephone", 2),
        ("rehearsed", 2),
    ):
        base = run / "telephone/lexical/office-grace2"
        folder = (
            run / "telephone/lexical" / f"office-grace{grace}"
            if mode == "always"
            else run / "action-spoken" / mode / "telephone"
        )
        counts = defaultdict(Counter)
        lags = defaultdict(list)
        same = Counter()
        for row, _ in inputs("telephone"):
            fname = row["id"] + ".json"
            first = read(base / fname)["editions"]
            record = read(folder / fname)
            cases = record["editions"] if mode == "always" else record
            metrics = []
            for a, b in zip(first, cases, strict=True):
                gold = a["gold"]
                if b["gold"] != gold:
                    raise ValueError("Different handbook revision")
                if mode == "always":
                    if record["input"] != row["wav_sha256"]:
                        raise ValueError("Wrong caller")
                elif b["input"] != row["wav_sha256"]:
                    raise ValueError("Wrong caller")
                if file_hash(folder / b["wav"]) != b.get("output", b.get("sha256")):
                    raise ValueError("Changed spoken output")
                m = outcome(
                    "hours", gold, b["heard"], b["events"], row["question_end_s"]
                )
                metrics.append(m)
                two = [
                    [e for e in t["events"] if e["kind"] == "grounded"] for t in (a, b)
                ]
                if (
                    all(len(t) == 1 for t in two)
                    and two[0][0]["label"] == two[1][0]["label"]
                ):
                    same["identical_plan"] += 1
                    same["same_active_pcm"] += digest_signal(
                        base / a["wav"]
                    ) == digest_signal(folder / b["wav"])
            groups = [row["cohort"]]
            if groups == ["introduced"] and row["primary"]:
                groups.append("introduced-primary")
            for group in groups:
                c = counts[group]
                c["requests"] += 1
                for key in (
                    "field_correct",
                    "source_version",
                    "exact_spans",
                    "audible",
                    "joint",
                ):
                    c["all_" + key] += all(m[key] for m in metrics)
                grounding = all(
                    m["field_correct"] and m["source_version"] and m["exact_spans"]
                    for m in metrics
                )
                c["grounded_all"] += grounding
                c["grounded_all_one_timely_lookup"] += grounding and all(
                    m["one_after_end"] for m in metrics
                )
                c["revised_joint"] += metrics[1]["joint"]
                c["current_joint"] += metrics[0]["joint"]
                c["empty_audible"] += metrics[-1]["abstained"]
                lookups = metrics[0]["lookups_s"]
                c["current_no_lookup"] += not lookups
                c["current_multiple_lookups"] += len(lookups) > 1
                if len(lookups) == 1:
                    lags[group].append(
                        round(1000 * (lookups[0] - row["question_end_s"]))
                    )
        key = f"{mode}-{grace}"
        results[key] = {
            g: dict(c)
            | {
                "median_single_lookup_ms_from_annotated_end": median(lags[g])
                if lags[g]
                else None
            }
            for g, c in counts.items()
        }
        voice_matches[key] = dict(same)
    write_json(
        ROOT / "results/recorded-fields-grounding-audit.json",
        {"panels": results, "waveforms": voice_matches},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("action", choices=("audit", *ARMS))
    p.add_argument("--device", default="cuda")
    p.add_argument("--local", action="store_true")
    a = p.parse_args()
    with (a.run / ("recorded-audit-" + a.action + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if a.action == "audit":
            audit(a.run)
        else:
            recognition(a.run, a.action)
            if a.action == "rehearsed":
                panels = (
                    ["dstc11", "social", "synthetic", "telephone"]
                    if not a.local
                    else ["local"]
                )
                spoken(a.run, a.action, panels, a.device)
