"""Compare paired changes in telephone hours recognition, false activations and complete replies."""

import argparse
from pathlib import Path

from src.admission import file_hash

from .corpus import ROOT, write_json
from .listener_review import read
from .recorded_fields import PARENT_RUN
from .telephone_views_fit import ARMS


def review(run):
    summary = {}
    outcomes = {}
    for arm in ("lexical", *ARMS):
        score = read(ROOT / f"results/telephone-listener-{arm}.json")
        path = (PARENT_RUN if arm == "lexical" else run) / f"decisions-{arm}.json"
        if file_hash(path) != score["decisions"]:
            raise ValueError("Changed caller decisions")
        data = read(path)
        pairs = {}
        for r in data:
            if r["group"] not in ("human", "social") or not r["outputs"]:
                continue
            pair = pairs.setdefault(r["id"], {})
            if r["group"] in pair or (
                "speaker" in pair and r["speaker"] != pair["speaker"]
            ):
                raise ValueError("Mismatched same-channel recordings")
            pair[r["group"]] = max(o["margin"] for o in r["outputs"])
            pair["speaker"] = r["speaker"]
        complete = [v for v in pairs.values() if "human" in v and "social" in v]
        actual = read(
            ROOT
            / (
                "results/schedule-voice-calls-parent.json"
                if arm == "lexical"
                else f"results/telephone-views-calls-{arm}.json"
            )
        )
        outcomes[arm] = {
            r["id"]: (
                r["input"],
                len(r["passed_editions"]) == 5
                if arm == "lexical"
                else all(m["joint"] for m in r["scores"].values()),
            )
            for r in actual["callers"]
            if r.get("panel", "telephone") == "telephone"
        }
        summary[arm] = {
            "listener": score["listener"],
            "matched_question_signoffs_with_endpoints": len(complete),
            "question_ranked_above_signoff": sum(
                v["human"] > v["social"] for v in complete
            ),
            "at_zero_accept_question_reject_signoff": sum(
                v["human"] > 0 >= v["social"] for v in complete
            ),
        }
    changed = {}
    for before, after in (("lexical", ARMS[0]), ("lexical", ARMS[1]), ARMS):
        a, b = outcomes[before], outcomes[after]
        if {k: v[0] for k, v in a.items()} != {k: v[0] for k, v in b.items()}:
            raise ValueError("Different replayed recordings")
        changed[before + "_to_" + after] = {
            "both_passed": sum(a[k][1] and b[k][1] for k in a),
            "gained": [k for k in a if b[k][1] and not a[k][1]],
            "lost": [k for k in a if a[k][1] and not b[k][1]],
        }
    write_json(
        ROOT / "results/telephone-views-comparison.json",
        {"paired_turns": summary, "paired_calls": changed},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    review(p.parse_args().run)
