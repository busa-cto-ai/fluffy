"""Compare token and sentence-average authority readouts on independent evidence edits."""

import argparse
import hashlib
import random
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path

import torch

from src.admission import file_hash

from .authority_attention_data import CLOCK_RUN, DESIGN, START, design, notices
from .authority_attention_fit import ARMS
from .binding_conflicts import assess as conflicts
from .clock_roles_data import editions
from .clock_roles_eval import fresh_cases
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

PROSE = ROOT / "data/authority-attention-prose.json"


def paragraphs(book):
    vocab = read(PROSE)
    source = next(editions("development", book, "fresh"))
    rng = random.Random(f"handbook-paragraph/{book}")
    family = [rng.choice(vocab)[i] for i in range(3)]
    target = book % 3
    for allowed in (True, False):
        active = [True] * 3
        active[target] = allowed
        lines = [
            family[f][int(not active[f])].format(source["full"][f]["value"])
            for f in source["order"]
        ]
        body = ". ".join(lines) + "."
        gold = []
        for f, s in enumerate(source["full"]):
            v = s["value"]
            if body.count(v) != 1:
                raise ValueError("Nonunique prose value")
            a = body.index(v)
            gold.append({"value": v, "span": [a, a + len(v)]} if active[f] else None)
        yield {
            "book": book,
            "body": body,
            "order": source["order"],
            "target": target,
            "direction": 0,
            "current": active,
            "gold": gold,
        }


def new_cases():
    cfg = design()
    for panel in ("decisions", "paragraphs"):
        for i in range(cfg["development_books"]):
            book = (
                cfg["development_start"]
                + 2 * i
                + (10000 if panel == "paragraphs" else 0)
            )
            rows = (
                paragraphs(book)
                if panel == "paragraphs"
                else notices("development", book, "composed")
            )
            for row in rows:
                yield row | {
                    "panel": panel,
                    "day": i % 5,
                    "title": SERVICES[(i // 3) % 3].capitalize() + " visitor schedule",
                    "edit": "current" if row["current"][row["target"]] else "withdrawn",
                    "layout": str(row["direction"]),
                }


@torch.inference_mode()
def evaluate(run, device):
    paths = {"start": START} | {arm: run / arm / "reader.pt" for arm in ARMS}
    models = {k: SpanPolicy.from_bundle(load(p)).eval() for k, p in paths.items()}
    archive = CLOCK_RUN / "decisions.json"
    if (
        file_hash(archive)
        != read(ROOT / "results/clock-roles-written.json")["decisions"]
    ):
        raise ValueError("Earlier results changed")
    reference = {
        (r["panel"], r["book"], r["edit"], r["layout"]): r for r in read(archive)
    }
    training = set(load(run / "plain.pt")["bodies"]) | set(
        load(run / "composed.pt")["bodies"]
    )
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    days, fields = torch.eye(5)[:, None, None], torch.eye(3)[:, None, None]
    results = []
    for r in chain(new_cases(), fresh_cases(), earlier_cases(read(PLACEMENT))):
        body = r.pop("body")
        digest = hashlib.sha256(body.encode()).hexdigest()
        if digest in training:
            raise ValueError("Evaluation body found in training")
        x, g, off = worker.encode(body, r["title"])
        predictions, target_scores = {}, {}
        for arm, model in models.items():
            bank = model.publish(x.float()[None], g[None])
            predictions[arm] = [
                model.extract(bank, days[r["day"]], fields[f], body, off)
                for f in range(len(r["gold"]))
            ]
            if "target" in r:
                sentence = x[g == r["order"].index(r["target"])].float()[None]
                member = torch.ones((1, 1, sentence.shape[1]), dtype=torch.bool)
                logits = model.binding.status(
                    model.binding.pool_authority(sentence, member)
                )[0, 0]
                target_scores[arm] = {
                    "current_minus_withdrawn": float(logits[1] - logits[2]),
                    "status": int(logits.argmax()),
                }
        if "target" not in r:
            prior = reference[r["panel"], r["book"], r["edit"], r["layout"]]
            if (digest, r["gold"], predictions["start"]) != (
                prior["body_sha256"],
                prior["gold"],
                prior["predicted"]["broad-cross"],
            ):
                raise ValueError("Archived decisions did not reproduce")
        results.append(
            r
            | {
                "body_sha256": digest,
                "predicted": predictions,
                "target_scores": target_scores,
            }
        )
    out = run / "decisions.json"
    write_json(out, results)
    detail = {}
    for arm in models:
        detail[arm] = {}
        for panel in ("decisions", "paragraphs"):
            bybook = defaultdict(list)
            for r in results:
                if r["panel"] == panel:
                    bybook[r["book"]].append(r)
            c = Counter()
            for rows in bybook.values():
                correct = [
                    r["predicted"][arm][r["target"]] == r["gold"][r["target"]]
                    for r in rows
                ]
                c.update(
                    books=1,
                    all_target_edits=all(correct),
                    target_spans=sum(correct),
                    editions=len(rows),
                )
                for a, b in zip(rows[::2], rows[1::2], strict=True):
                    if (
                        a["edit"] != "current"
                        or b["edit"] != "withdrawn"
                        or a["layout"] != b["layout"]
                    ):
                        raise ValueError("Not a matched authority change")
                    la, lb = (r["target_scores"][arm] for r in (a, b))
                    c.update(
                        opposites=1,
                        ordered=la["current_minus_withdrawn"]
                        > lb["current_minus_withdrawn"],
                        both_statuses=la["status"] == 1 and lb["status"] == 2,
                    )
            detail[arm][panel] = c
    ordinary = load(PREVIOUS / "ordinary-confirmation.pt")["rows"]
    opposing = load(PRIOR / "confirmation.pt")["rows"]
    conflict = load(READER.parents[1] / "conflict-novel.pt")["rows"]
    retained = {}
    for arm, m in models.items():
        a = assess_fields(m, ordinary, "cpu")
        retained[arm] = {
            "ordinary": [a["all_edits"], a["episodes"]],
            "opposing": scoped(m, opposing, "cpu")["paired"],
            "conflicting_spans": conflicts(m, conflict, "cpu")["counts"],
        }
    write_json(
        ROOT / "results/authority-attention-written.json",
        {
            "models": {a: file_hash(p) for a, p in paths.items()},
            "code": file_hash(Path(__file__)),
            "design": file_hash(DESIGN),
            "prose": file_hash(PROSE),
            "decisions": file_hash(out),
            "scores": {a: totals(results, a) for a in paths},
            "target_interventions": detail,
            "retention": retained,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    evaluate(a.run, a.device)
