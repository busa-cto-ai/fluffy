"""Audit matched spoken replays when only the input representation of the reader changes."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .corpus import write_json
from .panel import CONDITIONS


def review(root, out):
    results = {}
    for panel in ("weekdays", "interventions"):
        arms = {}
        reports = {}
        for mode in ("soft", "top1"):
            folder = root / (panel + "-" + mode)
            report = json.loads((folder / "report.json").read_text())
            rows = [
                json.loads(line)
                for line in (folder / "traces.jsonl").read_text().splitlines()
            ]
            table = {(r["question"], r["condition"]): r for r in rows}
            if (report["split"], report["recordings"], report["reader_query"]) != (
                "development",
                90,
                mode,
            ):
                raise ValueError("Incomplete or mismatched development replay")
            if len(table) != len(rows) or len(rows) != (
                90 if panel == "weekdays" else 630
            ):
                raise ValueError("Incorrect number of unique trials")
            if any(r["turn_count"] != 1 for r in rows):
                raise ValueError("A question did not produce exactly one decision")
            expected = Counter(
                {"default": 36, "exception": 54}
                if panel == "weekdays"
                else dict.fromkeys((*CONDITIONS, "missing_field"), 90)
            )
            if Counter(r["condition"] for r in rows) != expected:
                raise ValueError("Unbalanced condition count")
            reports[mode] = report
            arms[mode] = table
        if (
            reports["soft"]["weights"] != reports["top1"]["weights"]
            or arms["soft"].keys() != arms["top1"].keys()
        ):
            raise ValueError("Different candidate or trial sets")
        changes = defaultdict(lambda: defaultdict(Counter))
        for key, left in arms["soft"].items():
            right = arms["top1"][key]
            for name in ("input_sha256", "expected", "expected_utterance"):
                if left[name] != right[name]:
                    raise ValueError("Mismatched stimulus or scoring key")
            for name in (
                "query",
                "candidates",
                "source",
                "version",
                "address",
                "section",
                "site",
                "day",
                "field",
            ):
                if left["result"].get(name) != right["result"].get(name):
                    raise ValueError(
                        "Acoustic interpretation or retrieval path changed"
                    )
            for metric in ("span_correct", "content_correct", "spoken_correct"):
                a, b = left[metric], right[metric]
                outcome = (
                    ("both_correct" if a else "both_wrong")
                    if a == b
                    else ("gained" if b else "lost")
                )
                changes[key[1]][metric][outcome] += 1
        results[panel] = {"reports": reports, "matched_outcomes": changes}
    write_json(
        out,
        {
            "split": "development",
            "intervention": "Same microphone, learned search query, authorized source and revision, reader and voice weights. Feed either the original acoustic day/field posteriors or their acoustic top-1 categories to the same reader.",
            "panels": results,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    review(a.root, a.out)
