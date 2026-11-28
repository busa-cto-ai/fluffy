"""Probe whether other field queries find the applicable row on observed exception failures."""

import argparse
from collections import Counter
from pathlib import Path

import torch

from .corpus import DAYS, FIELDS, ROOT, write_json
from .default_rule_exceptions import cases
from .evidence import SpanPolicy, TextWorker
from .listener_review import read
from .reasoning_data import BASE
from .weekday_states import load


@torch.inference_mode()
def audit(run):
    worker = TextWorker("modern", "cpu", directory=BASE / "modernbert")
    model = SpanPolicy.from_bundle(load(run / "mixed/reader.pt")).eval()
    rows = read(run / "exceptions/mixed/traces.json")
    books = {}
    counts = Counter()
    for row in rows:
        if row["condition"] == "empty":
            continue
        day = DAYS.index(row["trace"]["day"])
        field = FIELDS.index(row["trace"]["field"])
        if DAYS[day] not in row["caller"] or FIELDS[field] not in row["caller"]:
            raise ValueError("Expected correctly heard weekday and field")
        key = (day, field, row["condition"])
        if key not in books:
            _, pack, gold = next(
                x for x in cases(day, field) if x[0] == row["condition"]
            )
            doc = pack.docs[gold["source"]]
            body = doc["sections"]["entry"]
            x, g, offsets = worker.encode(body, title=doc["title"])
            bank = model.publish(x[None].float(), g[None])
            predictions = []
            for f in range(len(FIELDS)):
                scores, _, _ = model(
                    bank,
                    torch.eye(len(DAYS))[day : day + 1, None],
                    torch.eye(len(FIELDS))[f : f + 1, None],
                )
                predictions.append(int(scores.argmax()) - 1)
            books[key] = (predictions, body, g, offsets)
        predictions, body, g, offsets = books[key]
        peers = [v for i, v in enumerate(predictions) if i != field]
        selected = predictions[field]
        trace = row["trace"]["evidence"]
        if trace:
            offset = next(
                i for i, (a, b) in enumerate(offsets) if a <= trace["span"][0] < b
            )
            if selected != int(g[offset]):
                raise ValueError("Published sentence choice differs from replay")
        elif selected >= 0:
            raise ValueError("Live replay returned null for a written sentence")
        veto = (
            selected >= 0
            and peers[0] >= 0
            and peers[0] == peers[1]
            and peers[0] != selected
        )
        if row["condition"] == "deleted" and not row["audible"]:
            counts["unsupported_spoken"] += 1
            # The target weekday is explicitly printed in exactly one sentence in these edited books.
            at = body.index(DAYS[day])
            where = next(i for i, (a, b) in enumerate(offsets) if a <= at < b)
            applicable = int(g[where])
            counts[
                f"other_fields_on_applicable_{sum(p == applicable for p in peers)}"
            ] += 1
            counts["unsupported_vetoed"] += int(veto)
        elif row["condition"] in ("default", "exception", "other-day"):
            counts["correct_supported"] += int(row["audible"] and row["span"])
            counts["correct_supported_vetoed"] += int(
                veto and row["audible"] and row["span"]
            )
    write_json(
        ROOT / "results/default-rule-agreement.json",
        {
            "scope": "Post-hoc diagnostic on the 20 spoken weekday requests. One applicable row per day by construction. Two voices repeat each question. Counts describe decisions on existing traces. No changed voice output was rendered.",
            "counts": counts,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    audit(p.parse_args().run)
