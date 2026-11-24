"""Score blinded listener annotations against the spoken evidence panel."""

import argparse
import json
from pathlib import Path


def score(report, reviews):
    trials = report["trials"]
    if set(reviews) != {t["clip"] for t in trials}:
        raise ValueError("Supply one review per blinded clip")
    groups = {}
    for trial in trials:
        fact = reviews[trial["clip"]]
        if not isinstance(fact, str) or not fact.strip():
            raise ValueError("Use the heard fact, <abstain>, or <unintelligible>")
        group = trial["kind"] if trial["expected"] is not None else "withheld"
        target = trial["expected"] or "<abstain>"
        bucket = groups.setdefault(group, {"correct": 0, "total": 0})
        # Preserve case, digit order and punctuation for identifiers.
        bucket["correct"] += int(fact.strip() == target)
        bucket["total"] += 1
    return groups


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("reviews", type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            score(json.loads(a.report.read_text()), json.loads(a.reviews.read_text())),
            indent=2,
        )
    )
