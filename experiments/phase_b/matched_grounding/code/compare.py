"""Compare rendered audio on the frozen external panel, retaining each swapped assignment pair."""

import argparse
import hashlib
import json
import wave
from collections import Counter
from pathlib import Path

from .common import DAYS, ROOT, WORK, dump, questions
from .panel import FRAME, panel


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def verify_pcm(path, digest, ticks):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Changed audio: {path}")
    with wave.open(str(path)) as audio:
        if audio.getparams()[:4] != (1, 2, 24000, FRAME * ticks):
            raise ValueError(f"Different answer window: {path}")


def compare(review_sheet=False):
    results = ROOT / "results"
    cases = list(panel())
    assert cases == read(ROOT / "data/comparison-panel.jsonl")
    replay = read(results / "replay-trials.jsonl")
    selected = {
        mode: [row for row in replay if row["mode"] == mode]
        for mode in ("pooled", "token")
    }
    selected["MoshiRAG"] = read(results / "moshirag-trials.jsonl")
    selected["MoshiRAG withheld"] = read(results / "moshirag-no-reference-trials.jsonl")
    qs = {q["id"]: q for q in questions("test")}
    review_items = {}
    review_keys = {}
    for name in ("pooled", "token", "MoshiRAG"):
        for row, case in zip(selected[name], cases, strict=True):
            assert row["id"] == case["id"]
            day = DAYS[qs[case["q"]]["role"]]
            key = hashlib.sha256((day + "\n" + row["transcript"]).encode()).hexdigest()[
                :12
            ]
            review_items[key] = {"day": day, "transcript": row["transcript"]}
            review_keys[name, row["id"]] = key
    if review_sheet:
        for key in sorted(review_items):
            print(json.dumps({"key": key, **review_items[key]}))
        return
    review_path = results / "transcript-interpretations.json"
    interpretations = (
        json.loads(review_path.read_text()) if review_path.exists() else {}
    )
    if interpretations:
        assert interpretations.keys() == review_items.keys()
        assert set(interpretations.values()) <= {"seven", "eleven", "other", "unclear"}
    summary = {
        "trials": len(cases),
        "recordings": len(qs),
        "systems": {},
        "paired_differences": {},
    }
    answers = {}
    for name, rows in selected.items():
        assert [r["id"] for r in rows] == [c["id"] for c in cases]
        decisions = {}
        voices, families = Counter(), Counter()
        for case, row in zip(cases, rows, strict=True):
            assert case["expected"] == row["expected"]
            q = qs[case["q"]]
            path = (
                Path(row["wav"])
                if "wav" in row
                else WORK / "replay" / name / (row["id"] + ".wav")
            )
            verify_pcm(path, row["sha256"], case["answer_ticks"])
            hit = row["expected"] == row["spoken"]
            decisions[row["id"]] = hit
            voices[q["voice"]] += hit
            families[q["family"]] += hit
        answers[name] = decisions
        summary["systems"][name] = {
            "correct": sum(decisions.values()),
            "both_assignments_correct": sum(
                decisions[q + "-swap0"] and decisions[q + "-swap1"] for q in qs
            ),
            "correct_by_voice_of_24": voices,
            "correct_by_wording_family_of_8": families,
        }
        if interpretations and name != "MoshiRAG withheld":
            summary["systems"][name]["reviewed_transcript_correct"] = sum(
                row["expected"] == interpretations[review_keys[name, row["id"]]]
                for row in rows
            )
    for name in ("pooled", "token", "MoshiRAG withheld"):
        other, ref = answers[name], answers["MoshiRAG"]
        comparison = Counter((other[k], ref[k]) for k in other)
        summary["paired_differences"][name + " vs grounded MoshiRAG"] = {
            "both_correct": comparison[True, True],
            "only_first_correct": comparison[True, False],
            "only_MoshiRAG_correct": comparison[False, True],
            "neither_correct": comparison[False, False],
            "accuracy_difference_pp": 100
            * (sum(other.values()) - sum(ref.values()))
            / len(cases),
        }
    dump(results / "system-comparison.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--review-sheet",
        action="store_true",
        help="Display transcript/day pairs without targets or arm labels.",
    )
    compare(parser.parse_args().review_sheet)
