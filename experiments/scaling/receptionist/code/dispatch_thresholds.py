"""Separate learned score ranking from each schedule head's calibrated decision threshold."""

import argparse
from pathlib import Path

import torch

from src.admission import file_hash

from .callers import HoursReadout
from .corpus import ROOT, write_json
from .listener_review import read
from .recorded_fields import PARENT_RUN, PUBLIC
from .weekday_states import load


@torch.inference_mode()
def compare(run):
    bank = PARENT_RUN / "caller-controls.pt"
    if (
        file_hash(bank)
        != read(ROOT / "results/telephone-listener-lexical.json")["control_bank"]
    ):
        raise ValueError("Caller bank changed")
    rows = load(bank)["records"]
    results = {}
    for arm in ("telephone", "continued", "rehearsed"):
        path = run / "action" / arm / "gate.pt"
        bundle = load(path)
        prior = read(ROOT / f"results/recorded-fields-action-detection-{arm}.json")
        if (
            prior["gate"] != file_hash(path)
            or prior["threshold"] != bundle["threshold"]
        ):
            raise ValueError("Different action checkpoint or operating threshold")
        head = HoursReadout(192).eval()
        head.load_state_dict(bundle["model"])
        groups = {"single": [], "social": [], "human": []}
        for row in rows:
            if row["group"] in groups:
                scores = [
                    head(h[None], torch.tensor([len(h)])).item() for h in row["states"]
                ]
                # A recording with no detected endpoint cannot trigger at any finite threshold.
                groups[row["group"]].append(max(scores, default=-float("inf")))
        for key, scores in groups.items():
            if (
                sum(s >= bundle["threshold"] for s in scores)
                != prior["counts"][key]["any_dispatch"]
            ):
                raise ValueError(
                    "Operating point differs from the streaming endpoint review"
                )
        if arm != "continued":
            groups.update(hours=[], unrelated=[])
            for row in read(PUBLIC)["rows"]:
                case = read(
                    run / "action-spoken" / arm / "dstc11" / (row["id"] + ".json")
                )[0]
                if case["input"] != row["wav_sha256"] or case["edition"] != "current":
                    raise ValueError("Wrong human-verbatim audio or edition")
                margins = [
                    e.get("schedule_margin", e.get("margin"))
                    for e in case["events"]
                    if e["kind"] in ("lookup", "lookup_skipped")
                ]
                groups[row["field"]].append(
                    max(margins, default=-float("inf")) + bundle["threshold"]
                )
        rank = {}
        for positive, negative in (
            ("single", "social"),
            ("human", "social"),
            ("hours", "unrelated"),
        ):
            if positive in groups:
                pairs = [(x, y) for x in groups[positive] for y in groups[negative]]
                rank[positive + "_vs_" + negative] = {
                    "pairs": len(pairs),
                    "positive_above": sum(x > y for x, y in pairs),
                    "tied": sum(x == y for x, y in pairs),
                }
        results[arm] = {
            "gate": prior["gate"],
            "threshold": bundle["threshold"],
            "rank": rank,
            "accepted": {
                key: {
                    "available": len(scores),
                    "at_zero": sum(v >= 0 for v in scores),
                    "at_calibrated_threshold": sum(
                        v >= bundle["threshold"] for v in scores
                    ),
                }
                for key, scores in groups.items()
            },
        }
    write_json(ROOT / "results/recorded-fields-action-thresholds.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    compare(p.parse_args().run)
