"""Retain compact paired predictions and check correspondence with independently rendered PCM."""

import csv
import json
from collections import defaultdict

from .common import ROOT, WORK, passages, questions


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def write(name, header, rows):
    with (ROOT / "results" / name).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def audit():
    rows = read(WORK / "reader-trials.jsonl")
    docs = list(passages("test"))
    qs = list(questions("test"))
    correct = {}
    by_query = defaultdict(dict)
    for r in rows:
        k = (r["seed"], r["mode"], r["q"])
        assert r["doc"] not in by_query[k]
        by_query[k][r["doc"]] = r["spoken"]
        assert r["spoken"] == r["prediction"]
        correct[r["mode"], r["seed"], r["q"], docs[r["doc"]]["text"]] = r["spoken"]
    assert len(by_query) == 6 * len(qs)
    assert all(len(v) == len(docs) for v in by_query.values())
    write(
        "reader-predictions.csv",
        ["seed", "reader", "recording"] + [str(i) for i in range(len(docs))],
        [[*k, *(v[i] for i in range(len(docs)))] for k, v in sorted(by_query.items())],
    )
    methods = ("two-call", "one-pointer", "one-lexical", "first")
    choices = defaultdict(dict)
    for r in read(WORK / "retrieval-trials.jsonl"):
        k = r["q"], r["pack"], r["source"], r["expected"]
        assert r["method"] not in choices[k]
        choices[k][r["method"]] = r
    assert len(choices) == len(qs) * 31
    data = []
    for k in sorted(choices):
        arms = choices[k]
        assert len({r["query"] for r in arms.values()}) == 1
        assert all(
            arms["two-call"][s] == arms["one-pointer"][s] for s in ("chosen", "spoken")
        )
        data.append(
            [
                *k,
                arms["two-call"]["query"],
                *(v for m in methods for v in [arms[m]["chosen"], arms[m]["spoken"]]),
            ]
        )
    write(
        "retrieval-predictions.csv",
        [
            "recording",
            "catalog",
            "expected_source",
            "expected_fact",
            "query",
            *(f"{m}_{f}" for m in methods for f in ("source", "spoken")),
        ],
        data,
    )
    trials = {r["id"]: r for r in read(ROOT / "data/comparison-panel.jsonl")}
    replay = read(ROOT / "results/replay-trials.jsonl")
    assert len({(r["id"], r["mode"]) for r in replay}) == len(replay) == 2 * len(trials)
    for r in replay:
        c = trials[r["id"]]
        assert (
            c["expected"] == r["expected"]
            and correct[r["mode"], 17, c["q"], c["passage"]] == r["spoken"]
        )
    print(
        f"Verified {len(rows)} reader outcomes, {len(choices) * len(methods)} retrieval outcomes and {len(replay)} rendered replays."
    )


if __name__ == "__main__":
    audit()
