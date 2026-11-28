"""Locate supported-span errors in the live reader's status, sentence and token decisions."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import FIELDS, ROOT, write_json
from .evidence import SpanPolicy, collate
from .listener_review import read
from .reasoning_data import BASE
from .weekday_states import load


@torch.inference_mode()
def audit(run):
    rows = load(run / "development.pt")["rows"]
    training = read(ROOT / "results/default-rule-training.json")
    report = {}
    for arm in ("parent", "mixed"):
        path = BASE / "reader.pt" if arm == "parent" else run / arm / "reader.pt"
        model = SpanPolicy.from_bundle(load(path)).eval()
        counts = defaultdict(Counter)
        for row in rows:
            x, g, y, day, field = collate([row], "cpu")
            bank = model.publish(x, g)
            sent, left, right = model(bank, day, field)
            chosen = sent[0].argmax(-1) - 1
            for j, (target, a, b) in enumerate(y[0].tolist()):
                reason = ""
                reachable = copy = False
                if target < 0:
                    reason = (
                        "correct_null" if chosen[j] < 0 else "unsupported_selection"
                    )
                else:
                    reachable = bool(bank[3][0, target])
                    inside = g[0] == target
                    l = int(left[0, j].masked_fill(~inside, -1e4).argmax())
                    ix = torch.arange(g.shape[1])
                    r = int(
                        right[0, j]
                        .masked_fill(~(inside & (ix >= l) & (ix <= l + 9)), -1e4)
                        .argmax()
                    )
                    copy = (l, r) == (a, b)
                    if not reachable:
                        reason = "status_excluded"
                    elif chosen[j] < 0:
                        reason = "returned_null"
                    elif chosen[j] != target:
                        reason = "different_sentence"
                    elif not copy:
                        reason = "token_boundary"
                    else:
                        reason = "correct_span"
                for name in (
                    row["layout"],
                    row["layout"] + "/" + FIELDS[j % len(FIELDS)],
                ):
                    group = counts[name]
                    group[reason] += 1
                    if target >= 0:
                        group["supported"] += 1
                        group["exact_if_gold_sentence"] += int(copy)
                        group["reachable_and_exact_if_gold_sentence"] += int(
                            reachable and copy
                        )
        for name in ("daily", "default"):
            expected = training[arm]["fresh_dev"][name]
            if (counts[name]["correct_span"], counts[name]["correct_null"]) != (
                expected["exact"],
                expected["null"],
            ):
                raise ValueError("Live reader and registered score disagree")
        report[arm] = {"reader": file_hash(path), "by_layout_and_field": counts}
    write_json(ROOT / "results/default-rule-errors.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    audit(p.parse_args().run)
