"""Verify the schedule pointer on disjoint generated books, published text and older decisions."""

import argparse
import hashlib
from collections import Counter, defaultdict
from itertools import chain, groupby
from pathlib import Path

import torch

from src.admission import file_hash

from .authority_attention_eval import new_cases
from .corpus import ROOT, write_json
from .decision_cases import written_cases
from .evidence import SpanPolicy, TextWorker
from .listener_review import read
from .mixed_notice_eval import mixed_cases
from .range_data import SIZES, example
from .range_fit import CONFIRM, PARENT
from .range_panels import availability_panel, panels
from .range_reader import clock_value
from .range_scope import RESERVE, support_examples
from .reasoning_data import BASE
from .voice_text import reply
from .weekday_states import load


@torch.inference_mode()
def evaluate(run, device, candidate):
    parent = SpanPolicy.from_bundle(load(PARENT)).eval()
    weights = run / candidate / "reader.pt"
    child = SpanPolicy.from_bundle(load(weights)).eval()
    expected = (
        read(ROOT / "results/clock-range-availability-fit.json")["reader"]
        if candidate == "availability"
        else read(ROOT / "results/clock-range-fit.json")["readers"]["ranges"]
    )
    if file_hash(weights) != expected:
        raise ValueError("Wrong candidate checkpoint")
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    days, fields = torch.eye(5)[:, None, None], torch.eye(3)[:, None, None]
    scores = defaultdict(lambda: defaultdict(Counter))
    trials = []
    trained = set(load(run / "training.pt")["bodies"])

    if candidate == "availability":
        trained.update(load(run / "availability.pt")["bodies"])

    def encode(body, title):
        digest = hashlib.sha256(body.encode()).hexdigest()
        if digest in trained:
            raise ValueError("Training passage found in validation")
        x, g, off = worker.encode(body, title)
        b = child.publish(x.float()[None], g[None])
        return digest, b, off

    def compare(b, d, f, body, off):
        return [
            m.extract(bank, days[d], fields[f], body, off)
            for m, bank in ((parent, b.parent), (child, b))
        ]

    for i in range(SIZES["development"]):
        pair = []
        for rev in (0, 1):
            r = example("development", i, rev)
            gold = r["gold"]
            digest, b, off = encode(r["body"], r["title"])
            results = [compare(b, k // 2, k % 2, r["body"], off) for k in range(10)]
            pair.append((gold, results))
            for j, arm in enumerate(("parent", candidate)):
                pred = [v[j] for v in results]
                scores[arm]["generated"].update(
                    editions=1,
                    all_fields=pred == gold,
                    questions=10,
                    exact=sum(a == v for a, v in zip(pred, gold, strict=True)),
                    routed=j == 1 and b.use_ranges,
                )
        for k in range(10):
            old, new = (v[0][k] for v in pair)
            if old is None or new is None or old["value"] == new["value"]:
                continue
            for j, arm in enumerate(("parent", candidate)):
                scores[arm]["generated"].update(
                    changed=1, changed_both_exact=all(a[k] == v[k][j] for a, v in pair)
                )
    for dataset in (written_cases(), new_cases(), mixed_cases()):
        for r in dataset:
            digest, b, off = encode(r["body"], r["title"])
            for j, arm in enumerate(("parent", candidate)):
                m, bank = (parent, b.parent) if j == 0 else (child, b)
                pred = [
                    m.extract(bank, days[r["day"]], f, r["body"], off) for f in fields
                ]
                scores[arm][r["panel"]].update(
                    editions=1,
                    all_fields=pred == r["gold"],
                    range_routed=j == 1 and b.use_ranges,
                )
    for i in range(96):
        for body, gold in support_examples("development", i):
            _, b, off = encode(body, "Library visitor schedule")
            pred = [compare(b, k // 2, k % 2, body, off)[1] for k in range(10)]
            scores[candidate]["new_support_pairs"].update(
                editions=1,
                complete=gold == pred,
                questions=10,
                exact=sum(a == v for a, v in zip(pred, gold, strict=True)),
            )
    public = (r for r, _ in chain(panels(), availability_panel()) if r["body"])
    for _, rows in groupby(public, key=lambda r: (r["document"], r["view"])):
        rows = list(rows)
        r = rows[0]
        digest, b, off = encode(r["body"], r["title"])
        for r in rows:
            p, q = compare(b, r["day"], r["field"], r["body"], off)
            for arm, span in (("parent", p), ("normalized", p), (candidate, q)):
                raw = span["value"] if span else None
                out = reply(r["field"], raw if arm == "parent" else clock_value(raw))
                goal = reply(r["field"], r["value"])
                c = scores[arm][r["view"]]
                supported = r["value"] is not None
                c.update(
                    questions=1,
                    supported=supported,
                    exact=span == r["span"],
                    correct_plan=out == goal,
                    supported_exact=supported and span == r["span"],
                    supported_plan=supported and out == goal,
                    unsupported_numeric=not supported and out != goal,
                )
                trials.append(
                    {k: v for k, v in r.items() if k not in ("title", "body")}
                    | {
                        "body_sha256": digest,
                        "arm": arm,
                        "route": b.use_ranges if arm == candidate else False,
                        "prediction": span,
                        "plan": out,
                    }
                )
    dest = run / (candidate + "-written.json")
    write_json(dest, trials)
    write_json(
        ROOT / f"results/clock-range-written-{candidate}.json",
        {
            "reader": file_hash(weights),
            "additional_confirmation": file_hash(RESERVE),
            "parent": file_hash(PARENT),
            "confirmation": file_hash(CONFIRM),
            "code": file_hash(Path(__file__)),
            "rows": file_hash(dest),
            "scores": scores,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("candidate", choices=("ranges", "availability"))
    a = p.parse_args()
    evaluate(a.run, a.device, a.candidate)
