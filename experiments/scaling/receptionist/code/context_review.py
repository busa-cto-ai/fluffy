"""Distinguish evidence applicability from microphone, retrieval and rendering errors."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import write_json
from .evidence import SpanPolicy, TextWorker
from .passage_context import ARMS, passage_cases


def outside(span, bounds):
    return bool(span) and (
        bounds is None
        or not (bounds[0] <= span["span"][0] < span["span"][1] <= bounds[1])
    )


@torch.inference_mode()
def oracle(directory, reader, out, device):
    bundle = torch.load(reader, map_location="cpu", weights_only=True)
    worker = TextWorker(bundle["encoder"], device, directory=directory / "modernbert")
    model = SpanPolicy.from_bundle(bundle).eval().to(device)
    banks = {}
    trials = []
    for row, arm, pack, gold in passage_cases("development"):
        doc = pack.docs[gold["source"]]
        identity = (pack.scope, doc["id"], doc["version"])
        body = doc["sections"]["entry"]
        if identity not in banks:
            x, g, offsets = worker.encode(body, title=doc["title"])
            bank = model.publish(x.float().to(device)[None], g.to(device)[None])
            prefix = f"Source title: {doc['title']}. Section: entry. Passage: "
            n = len(worker.tok(prefix + body).input_ids)
            banks[identity] = (bank, offsets, n)
        bank, offsets, n = banks[identity]
        found = model.extract(
            bank,
            torch.eye(5, device=device)[None, row["day"] : row["day"] + 1],
            torch.eye(3, device=device)[None, row["field"] : row["field"] + 1],
            body,
            offsets,
        )
        key = gold["evidence"]
        trials.append(
            {
                "question": row["id"],
                "arm": arm,
                "tokens": n,
                "bytes": len(body.encode()),
                "span_correct": found
                == ({"span": key["span"], "value": key["value"]} if key else None),
                "superseded_span": arm != "neutral_split"
                and outside(found, gold["current_range"]),
                "selected": found,
                "gold": key,
            }
        )
    write_json(
        out, {"reader": file_hash(reader), "documents": len(banks), "trials": trials}
    )


def report(replays, oracle_path):
    data = json.loads((replays / "report.json").read_text())
    if data["panel"] != "passage-context" or data["split"] != "development":
        raise ValueError("Expected development passage replays")
    raw = [
        json.loads(line) for line in (replays / "traces.jsonl").read_text().splitlines()
    ]
    isolated = json.loads(oracle_path.read_text())
    if data["weights"]["reader"] != isolated["reader"]:
        raise ValueError("Reader checkpoints differ")
    probes = {(r["question"], r["arm"]): r for r in isolated["trials"]}
    groups = defaultdict(dict)
    for r in raw:
        groups[r["condition"]][r["question"]] = r
    base = groups["current_only"]
    if len(base) != 45 or len(raw) != len(probes) or set(groups) != set(ARMS):
        raise ValueError("Incomplete panel")
    scores = {}
    for arm, rows in groups.items():
        assert rows.keys() == base.keys()
        metrics = data["scores"][arm].copy()
        oracle_rows = [probes[q, arm] for q in rows]
        counts = [r["tokens"] for r in oracle_rows]
        metrics.update(
            tokens_including_metadata=[min(counts), max(counts)],
            oracle_span_correct=sum(r["span_correct"] for r in oracle_rows),
            oracle_superseded_span=sum(r["superseded_span"] for r in oracle_rows),
            wrong_spoken_with_span_on_unanswerable=sum(
                r["result"].get("evidence") is not None
                and r["expected"]["evidence"] is None
                and not r["spoken_correct"]
                for r in rows.values()
            ),
            spoken_gains_vs_current=sum(
                r["spoken_correct"] and not base[q]["spoken_correct"]
                for q, r in rows.items()
            ),
            spoken_losses_vs_current=sum(
                not r["spoken_correct"] and base[q]["spoken_correct"]
                for q, r in rows.items()
            ),
        )
        if arm == "history_only":
            # The correct answer switches to abstention, so the paired fact contrast is undefined.
            del metrics["spoken_gains_vs_current"], metrics["spoken_losses_vs_current"]
        for q, row in rows.items():
            assert row["input_sha256"] == base[q]["input_sha256"]
            assert row["expected"]["source"] == base[q]["expected"]["source"]
            for k in ("query", "candidates", "site", "field", "day", "source"):
                assert row["result"].get(k) == base[q]["result"].get(k)
        scores[arm] = metrics
    return {
        "split": data["split"],
        "recordings": len(base),
        "trials": len(raw),
        "handbooks": len({r["expected"]["scope"] for r in base.values()}),
        "handbook_revisions": isolated["documents"],
        "weights": data["weights"],
        "scores": scores,
        "artifacts": {
            str(p): file_hash(p)
            for p in (replays / "report.json", replays / "traces.jsonl", oracle_path)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("oracle")
    run.add_argument("directory", type=Path)
    run.add_argument("out", type=Path)
    run.add_argument("--reader", type=Path)
    run.add_argument("--device", default="cpu")
    review = commands.add_parser("report")
    review.add_argument("replays", type=Path)
    review.add_argument("oracle", type=Path)
    review.add_argument("out", type=Path)
    a = parser.parse_args()
    if a.command == "oracle":
        oracle(a.directory, a.reader or a.directory / "reader.pt", a.out, a.device)
    else:
        write_json(a.out, report(a.replays, a.oracle))
