"""Verify frozen replay traces and compare service, corpus, and value interventions."""

import argparse
from collections import defaultdict
from pathlib import Path

from src.admission import file_hash

from .corpus import ROOT, write_json
from .listener_review import read
from .measure import abstains
from .service_intent_probe import SCRIPTS


def report(run):
    traces, scores, by_arm = {}, {}, {}
    scripts = {
        question: i
        for i, (_, *questions) in enumerate(SCRIPTS)
        for question in questions
    }
    for arm in (
        "slots-37",
        "speech-37",
        "slots-83",
        "speech-83",
        "speech-37-zero-values",
    ):
        path = run / "replay" / arm / "turns.json"
        traces[arm] = file_hash(path)
        manifest = read(ROOT / f"results/service-fusion-replay-{arm}.json")
        if traces[arm] != manifest["traces"]:
            raise ValueError("Changed replay traces")
        rows = read(path)
        by_arm[arm] = {(r["input"], r["edition"]): r for r in rows}
        if len(rows) != len(by_arm[arm]):
            raise ValueError("Duplicate replay")
        pairs = defaultdict(list)
        for r in rows:
            key = (r["speaker"], scripts[r["question"]], r["edition"])
            pairs[key].append(r)
        if any(
            len(v) != 2 or {r["service"] for r in v} != {0, 1} for v in pairs.values()
        ):
            raise ValueError("Incomplete service contrast")
        both_present = [v for v in pairs.values() if all(r["target"] for r in v)]
        scores[arm] = {
            "both_services_available_pairs": len(both_present),
            "both_services_fully_correct": sum(
                all(r["scores"]["joint"] for r in v) for v in both_present
            ),
            "joint_turns": sum(r["scores"]["joint"] for r in rows),
            "audible_empty_abstentions": sum(
                abstains(r["heard"]) for r in rows if r["edition"] == "empty"
            ),
        }
    baseline = by_arm["slots-37"]
    for name, cohort in by_arm.items():
        if name.endswith("zero-values"):
            continue
        if set(cohort) != set(baseline) or any(
            (r["source"], r["revision"], r["expected"], r["target"])
            != tuple(
                baseline[k][field]
                for field in ("source", "revision", "expected", "target")
            )
            for k, r in cohort.items()
        ):
            raise ValueError("Unmatched input, document, or annotations")
    masked = by_arm["speech-37-zero-values"]
    normal = by_arm["speech-37"]
    example = []
    for k, r in masked.items():
        if r["service"] == 1:
            n = normal[k]
            event = next(e for e in n["events"] if e["kind"] == "grounded")
            example.append(
                {
                    **{
                        field: n[field]
                        for field in (
                            "input",
                            "edition",
                            "question",
                            "expected",
                            "heard",
                        )
                    },
                    **{
                        field: event.get(field)
                        for field in (
                            "query",
                            "address",
                            "source",
                            "version",
                            "evidence",
                        )
                    },
                    "ablated_heard": r["heard"],
                }
            )
    write_json(
        ROOT / "results/service-fusion-paired-replay.json",
        {
            "traces": traces,
            "scores": scores,
            "masked_value_control": {
                "turns": len(masked),
                "audible_abstentions_normal": sum(
                    abstains(normal[k]["heard"]) for k in masked
                ),
                "audible_abstentions_zero_values": sum(
                    abstains(r["heard"]) for r in masked.values()
                ),
            },
            "first_phone_question": example,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    report(parser.parse_args().run)
