"""Compare paired development scores and measure pitch within sustained speech."""

import argparse
import random
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from src.admission import file_hash

from .corpus import ROOT, write_json
from .listener_review import read
from .measure import prosody
from .schedule_voice_data import ANCHORS, pairs
from .voice import read_pcm
from .voice_comparison import write_at_matched_level


def sustained(pcm):
    """Crop to the first and last three consecutive 10 ms windows above 200 PCM16 RMS."""
    n = len(pcm) // 240
    if n < 3:
        raise ValueError("Voice waveform too short")
    windows = pcm[: n * 240].astype(np.float64).reshape(n, 240)
    active = (np.square(windows).mean(1) >= 200**2).astype(int)
    starts = np.flatnonzero(np.convolve(active, np.ones(3, dtype=int), "valid") == 3)
    if not len(starts):
        raise ValueError("No sustained voice in schedule output")
    lo, hi = int(starts[0]) * 240, (int(starts[-1]) + 3) * 240
    return pcm[lo:hi], lo, hi


def compare(run, arms):
    all_pairs = pairs("development")
    stats = {}
    support = {}
    for arm in arms:
        root = run / "eval" / arm
        result = read(ROOT / f"results/schedule-voice-eval-{arm}.json")
        for mode in (
            ("reference", "mimi") if arm == "controls" else ("separate", "together")
        ):
            values = []
            for i, pair in enumerate(all_pairs):
                root_ref = run / "eval/controls"
                refwav = root_ref / f"pair-{i:03d}-reference.wav"
                wav = root / f"pair-{i:03d}-{mode}.wav"
                expected = result["cases"]["pair-" + mode][i]
                detail = read(wav.with_suffix(".json"))
                if (
                    expected["sha256"] != file_hash(wav)
                    or detail["sha256"] != expected["sha256"]
                    or detail["reference"]
                    != read(refwav.with_suffix(".json"))["reference"]
                ):
                    raise ValueError("Different matched answer")
                actual, a, b = sustained(read_pcm(wav))
                ref, c, d = sustained(read_pcm(refwav))
                acoustic = prosody(actual, ref)
                values.append(
                    {
                        "values": detail["values"],
                        "exact": detail["exact"],
                        "anchor": pair in ANCHORS,
                        "active_duration_ratio": (b - a) / (d - c),
                        "start_shift_ms": (a - c) / 24,
                        "end_shift_ms": (b - d) / 24,
                        "f0_contour_correlation": acoustic.get(
                            "f0_contour_correlation"
                        ),
                    }
                )
            name = arm + "-" + mode
            support[name] = values
            stats[name] = {
                k: median(r[k] for r in values if r[k] is not None)
                for k in (
                    "active_duration_ratio",
                    "start_shift_ms",
                    "end_shift_ms",
                    "f0_contour_correlation",
                )
            }
            stats[name]["pitch_pairs"] = sum(
                r["f0_contour_correlation"] is not None for r in values
            )
    matched = {}
    if "together-together" in support:
        end = support["together-together"]
        for name, old in support.items():
            matched[name] = {}
            for key in ("values", "exact"):
                correct = [(a[key], b[key]) for a, b in zip(old, end, strict=True)]
                matched[name][key] = {
                    "gained": correct.count((False, True)),
                    "lost": correct.count((True, False)),
                    "both_correct": correct.count((True, True)),
                    "neither": correct.count((False, False)),
                }
    return {"paired_to_whole_fit": matched, "sustained_speech": stats}


def blind(run):
    all_pairs = pairs("development")
    # Include the known ambiguous anchor and sample two further answers independently of scores.
    rng = random.Random(9017)
    chosen = [
        all_pairs.index(ANCHORS[0]),
        *rng.sample([i for i, p in enumerate(all_pairs) if p not in ANCHORS], 2),
    ]
    dest = run / "listen"
    dest.mkdir(exist_ok=True)
    assignments = [("parent", "separate"), ("together", "together")]
    keys = []
    # Reverse at least once, so alternating labels and fixed side preference can be distinguished.
    ordering = [0, 1, rng.randrange(2)]
    rng.shuffle(ordering)
    for j, (i, swap) in enumerate(zip(chosen, ordering, strict=True), 1):
        for k, letter in enumerate("AB"):
            arm, mode = assignments[k ^ swap]
            src = run / "eval" / arm / f"pair-{i:03d}-{mode}.wav"
            detail = read(src.with_suffix(".json"))
            if file_hash(src) != detail["sha256"]:
                raise ValueError("Listening source changed")
            target = dest / f"{j}{letter}.wav"
            gain = write_at_matched_level(src, target)
            keys.append(
                {
                    "clip": target.name,
                    "source": detail["sha256"],
                    "sha256": file_hash(target),
                    "gain": gain,
                    "arm": arm,
                    "rendering": mode,
                    "text": detail["text"],
                }
            )
    write_json(run / "listen-key.json", keys)


def compare_calls(run, *, other_run=None, challenger="together"):
    arms = ("parent", challenger)
    summaries = [
        read(ROOT / f"results/schedule-voice-calls-{arm}.json") for arm in arms
    ]
    keys = ("field", "source", "version", "field_evidence", "evidence", "label")
    c = Counter()
    for a, b in zip(*(v["callers"] for v in summaries), strict=True):
        if (a["id"], a["input"], a["schedule"]) != (b["id"], b["input"], b["schedule"]):
            raise ValueError("Different callers or handbook answers")
        paths = [
            folder / "calls" / arm / (a["id"] + ".json")
            for folder, arm in zip((run, other_run or run), arms, strict=True)
        ]
        if [file_hash(p) for p in paths] != [a["record"], b["record"]]:
            raise ValueError("Call trace changed")
        for old, new in zip(*(read(p) for p in paths), strict=True):
            if (old["edition"], old["gold"]) != (new["edition"], new["gold"]):
                raise ValueError("Edited handbook changed between voices")
            plans = [
                [
                    tuple(e.get(k) for k in keys)
                    for e in t["events"]
                    if e["kind"] == "grounded"
                ]
                for t in (old, new)
            ]
            c["editions"] += 1
            c["identical_grounded_plans"] += plans[0] == plans[1]
            c["editions_with_one_grounded_plan_each"] += all(len(p) == 1 for p in plans)
        old_pass = len(a["passed_editions"]) == 5
        new_pass = len(b["passed_editions"]) == 5
        c["callers"] += 1
        c["both_passed"] += old_pass and new_pass
        c["gained"] += new_pass and not old_pass
        c["lost"] += old_pass and not new_pass
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--listen", action="store_true")
    a = p.parse_args()
    report = compare(a.run, ("controls", "parent", "separate", "together"))
    report["matched_calls"] = compare_calls(a.run)
    write_json(ROOT / "results/schedule-voice-comparison.json", report)
    if a.listen:
        blind(a.run)
