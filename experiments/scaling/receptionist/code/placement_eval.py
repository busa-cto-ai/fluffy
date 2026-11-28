"""Score exact source spans and false authorization under paired notice placement."""

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import FIELDS, ROOT, SERVICES, write_json
from .evidence import SpanPolicy, TextWorker
from .field_binding_data import PRIOR
from .instruction_scope import PREVIOUS
from .listener_review import read
from .ordinary_fields_fit import assess_fields
from .placement_data import DESIGN, books, layouts
from .placement_fit import ARMS
from .reasoning_data import BASE
from .recorded_fields import READER
from .scope_evaluation import scoped
from .telephone_views_eval import panels
from .telephone_views_reader import move_status
from .weekday_states import load


def cases(cfg):
    for ix, panel in enumerate(("crossed", "novel", "reserved")):
        count = cfg["books_per_development_family"]
        for r in books(panel, cfg["development_start"] + ix * count, count):
            for layout, body, spans in layouts(r):
                yield {
                    "panel": panel,
                    "book": r["episode"],
                    "edit": r["edit"],
                    "layout": layout,
                    "body": body,
                    "title": SERVICES[r["episode"] % 3].capitalize()
                    + " visitor schedule",
                    "day": r["day"],
                    "gold": [
                        s if flag else None
                        for s, flag in zip(spans, r["current"], strict=True)
                    ],
                }
    for _, row, _, edits, _ in panels(True):
        for edit, pack, gold in edits:
            if edit == "empty":
                continue
            for layout, (handbook, ref) in (
                ("original", (pack, gold)),
                ("moved", move_status(pack, gold)),
            ):
                doc = handbook.docs[ref["source"]]
                yield {
                    "panel": "earlier-calls",
                    "book": row["id"],
                    "edit": edit,
                    "layout": layout,
                    "body": doc["sections"]["entry"],
                    "title": doc["title"],
                    "day": 0,
                    "gold": [ref["spans"][f] for f in FIELDS[:2]],
                }


def totals(rows, arm):
    summary = {}
    for panel in dict.fromkeys(r["panel"] for r in rows):
        seen = [r for r in rows if r["panel"] == panel]
        books_exact = defaultdict(lambda: True)
        counts = defaultdict(Counter)
        for r in seen:
            pred, gold = r["predicted"][arm], r["gold"]
            exact = pred == gold
            books_exact[r["book"]] &= exact
            for label in ("both", r["layout"]):
                c = counts[label]
                c["bodies"] += 1
                c["exact"] += exact
                c["fully_current_bodies"] += all(gold)
                c["fully_current_exact"] += all(gold) and exact
                for got, target in zip(pred, gold, strict=True):
                    if target is None:
                        c["withdrawn"] += 1
                        c["withdrawn_returned"] += got is not None
                    else:
                        c["current"] += 1
                        c["current_exact"] += got == target
        summary[panel] = {
            "books": len(books_exact),
            "complete_books": sum(books_exact.values()),
            "layouts": counts,
        }
    return summary


@torch.inference_mode()
def evaluate(run, device):
    cfg = read(DESIGN)
    training = set(load(run / "notice-means.pt")["bodies"])
    paths = {"parent": READER} | {arm: run / arm / "reader.pt" for arm in ARMS}
    # The small readouts run on CPU. All arms share each frozen encoder output.
    models = {k: SpanPolicy.from_bundle(load(p)).eval() for k, p in paths.items()}
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    field_queries = torch.eye(3)[:, None, None]
    day_queries = torch.eye(5)[:, None, None]
    rows = []
    for r in cases(cfg):
        body = r.pop("body")
        digest = hashlib.sha256(body.encode()).hexdigest()
        if digest in training:
            raise ValueError("Development text overlaps with training")
        x, g, off = worker.encode(body, r["title"])
        guesses = {}
        for arm, model in models.items():
            bank = model.publish(x.float()[None], g[None])
            guesses[arm] = [
                model.extract(bank, day_queries[r["day"]], field_queries[f], body, off)
                for f in range(len(r["gold"]))
            ]
        rows.append(r | {"body_sha256": digest, "predicted": guesses})
    out = run / "field-decisions.json"
    write_json(out, rows)
    summary = {arm: totals(rows, arm) for arm in models}
    hist = read(ROOT / "results/telephone-views-reader.json")["scores"]
    for layout in ("original", "moved"):
        if (
            summary["parent"]["earlier-calls"]["layouts"][layout]["exact"]
            != hist[layout]["all_weekdays_exact"]
        ):
            raise ValueError("The parent did not reproduce the earlier reader results")
    regress = {}
    for arm, model in models.items():
        reg = assess_fields(
            model, load(PREVIOUS / "ordinary-confirmation.pt")["rows"], "cpu"
        )
        regress[arm] = {
            "opposing_rules": scoped(
                model, load(PRIOR / "confirmation.pt")["rows"], "cpu"
            )["paired"],
            "ordinary": {k: reg[k] for k in ("episodes", "full", "hours", "all_edits")},
        }
    write_json(
        ROOT / "results/authority-placement-written.json",
        {
            "readers": {k: file_hash(p) for k, p in paths.items()},
            "protocol": file_hash(DESIGN),
            "evaluator": file_hash(Path(__file__)),
            "bank": file_hash(run / "notice-means.pt"),
            "decisions": file_hash(out),
            "scores": summary,
            "retention": regress,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    evaluate(a.run, a.device)
