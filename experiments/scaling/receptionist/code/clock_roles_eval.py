"""Measure field binding across real role changes, novel notices and earlier handbook failures."""

import argparse
import hashlib
from pathlib import Path

import torch

from src.admission import file_hash

from .binding_conflicts import assess as assess_conflicts
from .clock_roles_data import DESIGN, PRIOR_RUN, editions
from .clock_roles_fit import ARMS, START
from .corpus import ROOT, SERVICES, write_json
from .evidence import SpanPolicy, TextWorker
from .field_binding_data import PRIOR
from .instruction_scope import PREVIOUS
from .listener_review import read
from .ordinary_fields_fit import assess_fields
from .placement_data import DESIGN as PLACEMENT
from .placement_eval import cases as earlier_cases
from .placement_eval import totals
from .reasoning_data import BASE
from .recorded_fields import READER
from .scope_evaluation import scoped
from .weekday_states import load


def fresh_cases():
    cfg = read(DESIGN)
    for i in range(cfg["development_books"]):
        book = cfg["development_start"] + 2 * i
        for row in editions("development", book, "fresh"):
            yield {
                "panel": "new-role-pairs",
                "book": book,
                "edit": row["edit"],
                "layout": ("early", "late")[row["role"]],
                "day": i % 5,
                "gold": row["gold"],
                "body": row["body"],
                "title": SERVICES[i % 3].capitalize() + " visitor schedule",
            }


@torch.inference_mode()
def evaluate(run, device):
    paths = {"factored": READER, "start": START} | {
        arm: run / arm / "reader.pt" for arm in ARMS
    }
    models = {arm: SpanPolicy.from_bundle(load(p)).eval() for arm, p in paths.items()}
    for arm in ARMS:
        if read(ROOT / f"results/clock-roles-fit-{arm}.json")["reader"] != file_hash(
            paths[arm]
        ):
            raise ValueError("Unexpected reader export")
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    archived = PRIOR_RUN / "field-decisions.json"
    if (
        file_hash(archived)
        != read(ROOT / "results/authority-placement-written.json")["decisions"]
    ):
        raise ValueError("Earlier evaluation changed")
    earlier = {
        (r["panel"], r["book"], r["edit"], r["layout"]): r for r in read(archived)
    }
    train = set(load(PRIOR_RUN / "notice-means.pt")["bodies"])
    for style in ("narrow", "broad"):
        train.update(load(run / (style + ".pt"))["bodies"])
    day, field = torch.eye(5)[:, None, None], torch.eye(3)[:, None, None]
    rows = []
    for r in (*fresh_cases(), *earlier_cases(read(PLACEMENT))):
        body = r.pop("body")
        digest = hashlib.sha256(body.encode()).hexdigest()
        if digest in train:
            raise ValueError("Evaluation overlaps training")
        x, g, off = worker.encode(body, r["title"])
        pred = {}
        for arm, model in models.items():
            bank = model.publish(x.float()[None], g[None])
            pred[arm] = [
                model.extract(bank, day[r["day"]], field[f], body, off)
                for f in range(len(r["gold"]))
            ]
        if r["panel"] != "new-role-pairs":
            a = earlier[r["panel"], r["book"], r["edit"], r["layout"]]
            if (digest, r["gold"], pred["factored"], pred["start"]) != (
                a["body_sha256"],
                a["gold"],
                a["predicted"]["parent"],
                a["predicted"]["paired"],
            ):
                raise ValueError("Earlier comparison failed to reproduce")
        rows.append(r | {"body_sha256": digest, "predicted": pred})
    dest = run / "decisions.json"
    write_json(dest, rows)
    ordinary = load(PREVIOUS / "ordinary-confirmation.pt")["rows"]
    opposing = load(PRIOR / "confirmation.pt")["rows"]
    stability = {}
    conflicts = {
        panel: load(READER.parents[1] / f"conflict-{panel}.pt")["rows"]
        for panel in ("crossed", "novel")
    }
    for arm, m in models.items():
        a = assess_fields(m, ordinary, "cpu")
        stability[arm] = {
            "ordinary_all_edits": [a["all_edits"], a["episodes"]],
            "opposing": scoped(m, opposing, "cpu")["paired"],
            "conflicting_notices": {
                panel: assess_conflicts(m, records, "cpu")
                for panel, records in conflicts.items()
            },
        }
    prior_conflicts = read(ROOT / "results/field-binding-conflicts.json")
    for panel, result in stability["factored"]["conflicting_notices"].items():
        if result["counts"] != prior_conflicts[panel]["factored"]["counts"]:
            raise ValueError("Earlier conflict panel differs")
    write_json(
        ROOT / "results/clock-roles-written.json",
        {
            "design": file_hash(DESIGN),
            "evaluator": file_hash(Path(__file__)),
            "weights": {k: file_hash(p) for k, p in paths.items()},
            "decisions": file_hash(dest),
            "scores": {arm: totals(rows, arm) for arm in paths},
            "retention": stability,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    evaluate(a.run, a.device)
