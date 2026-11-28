"""Check same-seed reader changes on old, mixed and independently published passages."""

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
from .mixed_notices import ARMS, SEEDS, SOURCE, passages
from .reasoning_data import BASE
from .service_notices import CLOCK, MANIFEST, canonical, panel
from .voice_text import reply
from .weekday_states import load


def evaluate_public(models, worker):
    days, fields = torch.eye(5)[:, None, None], torch.eye(3)[:, None, None]
    counts = defaultdict(lambda: defaultdict(Counter))
    records = []
    rows = (r for r, _ in panel())
    for _, group in groupby(rows, key=lambda r: (r["document"], r["view"])):
        queries = list(group)
        body = queries[0]["body"]
        x, g, off = worker.encode(body, queries[0]["title"])
        for arm, model in models.items():
            bank = model.publish(x.float()[None], g[None])
            for r in queries:
                f = r["field"]
                span = model.extract(bank, days[r["day"]], fields[f], body, off)
                literal = span["value"] if span else None
                match = CLOCK.fullmatch(literal or "")
                normalized = canonical(match) if match else None
                expected = reply(f, r["value"])
                c = counts[arm][r["view"]]
                supported = r["value"] is not None
                c.update(
                    questions=1,
                    exact=span == r["span"],
                    supported=supported,
                    supported_exact=supported and span == r["span"],
                    correct_value=supported and normalized == r["value"],
                    plan=reply(f, literal) == expected,
                    supported_plan=supported and reply(f, literal) == expected,
                    oracle_supported_plan=supported
                    and reply(f, r["span"]["value"]) == expected,
                    after_copy_normalization=supported
                    and reply(f, normalized) == expected,
                    unsupported_exact=not supported and span is None,
                    unsupported_numeric_plan=not supported
                    and reply(f, literal) != expected,
                )
                records.append(
                    {k: v for k, v in r.items() if k not in ("body", "title")}
                    | {
                        "arm": arm,
                        "prediction": span,
                        "plan": reply(f, literal),
                        "groups": len(g.unique()),
                    }
                )
    return counts, records


def mixed_cases():
    for i in range(96):
        for edition in range(4):
            for row in passages("development", i, "mixed", edition):
                yield row | {"panel": "mixed", "day": i % 5, "edition": edition}


@torch.inference_mode()
def evaluate(run, device):
    old = read(ROOT / "results/decision-factors-written.json")
    archived = SOURCE / "written.json"
    if file_hash(archived) != old["decisions"]:
        raise ValueError("Archived reader decisions changed")
    prior = {(r["panel"], r["book"], r["body"]): r for r in read(archived)}
    models, hashes = {}, {}
    for seed in SEEDS:
        for arm in ("factors", *ARMS):
            name = f"{arm}-{seed}"
            path = (SOURCE if arm == "factors" else run) / name / "reader.pt"
            expected = (
                old["models"][name]
                if arm == "factors"
                else read(ROOT / f"results/mixed-notices-fit-{name}.json")["reader"]
            )
            if file_hash(path) != expected:
                raise ValueError("Unexpected model weights")
            hashes[name] = expected
            models[name] = SpanPolicy.from_bundle(load(path)).eval()
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    days, fields = torch.eye(5)[:, None, None], torch.eye(3)[:, None, None]
    data = load(run / "banks.pt")
    train = set(data["mixed_bodies"] + data["grouped_bodies"])
    tallies = defaultdict(lambda: defaultdict(Counter))
    books = defaultdict(list)
    details = []
    for row in chain(written_cases(), new_cases(), mixed_cases()):
        body, p = row["body"], row["panel"]
        h = hashlib.sha256(body.encode()).hexdigest()
        if h in train:
            raise ValueError("Training and evaluation bodies overlap")
        x, g, off = worker.encode(body, row["title"])
        x, g = x.float()[None], g[None]
        member = g[:, None] == torch.arange(len(row["order"]))[None, :, None]
        target = row["target"]
        gold = row["gold"]
        outputs = {}
        for name, m in models.items():
            b = m.publish(x, g)
            spans = [m.extract(b, days[row["day"]], f, body, off) for f in fields]
            route = (m.binding.decision(x, member)[0][0, :, 0] >= 0).tolist()
            outputs[name] = {"spans": spans, "route": route}
            if p != "mixed" and name.startswith("factors"):
                a = prior[p, row["book"], h]
                if a["outputs"][name]["spans"] != spans or a["gold"] != gold:
                    raise ValueError("Parent decisions did not reproduce")
            c = tallies[name][p]
            c.update(
                editions=1,
                all_fields=spans == gold,
                target_exact=spans[target] == gold[target],
            )
            books[name, p, row["book"]].append(spans == gold)
            for j, f in enumerate(row["order"]):
                if f != target:
                    k = "neighbor_current" if gold[f] else "neighbor_withdrawn"
                    c.update({k: 1, k + "_exact": spans[f] == gold[f]})
                if p == "mixed":
                    k = "explicit" if row["route"][j] else "ordinary"
                    c.update({k: 1, k + "_route_correct": route[j] == row["route"][j]})
            if p == "recombined":
                c.update(
                    ordinary_neighbors_routed_as_decisions=sum(
                        on
                        for f, on in zip(row["order"], route, strict=True)
                        if f != target
                    )
                )
        details.append(
            {
                "panel": p,
                "book": row["book"],
                "body": h,
                "gold": gold,
                "predictions": outputs,
            }
        )
    for (name, p, _), values in books.items():
        tallies[name][p].update(books=1, complete_books=all(values))
    public, traces = evaluate_public(models, worker)
    archive = run / "written-evaluation.json"
    write_json(archive, {"generated": details, "published": traces})
    write_json(
        ROOT / "results/mixed-notices-written.json",
        {
            "code": file_hash(Path(__file__)),
            "weights": hashes,
            "training": file_hash(run / "banks.pt"),
            "manifest": file_hash(MANIFEST),
            "published_evaluator": file_hash(
                Path(__file__).with_name("service_notices.py")
            ),
            "traces": file_hash(archive),
            "generated": tallies,
            "published": public,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    evaluate(a.run, a.device)
