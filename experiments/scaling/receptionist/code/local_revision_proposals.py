"""Inspect the written alternative behind abstentions recorded during partially revised calls."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import DAYS, FIELDS, ROOT, write_json
from .evidence import SpanPolicy, TextWorker
from .listener_review import read
from .local_revision import PANEL, cases
from .reader_ceilings import token_span
from .reasoning_data import BASE
from .voice_text import UNKNOWN, reply


@torch.inference_mode()
def assess(run, device):
    name = "supervised-7643"
    folder = run / name / PANEL
    weight = run / name / "reader.pt"
    if read(folder / "report.json")["weights"]["reader"] != file_hash(weight):
        raise ValueError("Wrong reader for replay")
    trace = folder / "traces.jsonl"
    records = {
        (r["question"], r["condition"]): r
        for r in map(json.loads, trace.read_text().splitlines())
    }
    model = (
        SpanPolicy.from_bundle(
            torch.load(weight, weights_only=True, map_location="cpu")
        )
        .eval()
        .to(device)
    )
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    rows = []
    counts = Counter()
    for q, condition, pack, gold in cases("development"):
        row = records[q["id"], condition]
        if row["expected"] != gold:
            raise ValueError("The reconstructed handbook changed")
        if not pack.docs:
            continue
        result = row["result"]
        doc = pack.docs[result["source"]]
        if doc["version"] != result["version"]:
            raise ValueError("The retrieved revision changed")
        section = result["section"]
        body = doc["sections"][section]
        x, g, offsets = worker.encode(body, title=doc["title"], section=section)
        state = model.publish(x.float().to(device)[None], g.to(device)[None])
        d, f = DAYS.index(result["day"]), FIELDS.index(result["field"])
        day = torch.eye(len(DAYS), device=device)[None, d : d + 1]
        field = torch.eye(len(FIELDS), device=device)[None, f : f + 1]
        scores, left, right = model(state, day, field)

        boundaries = (left[0, 0], right[0, 0], state[-1][0], offsets)
        actual = token_span(int(scores[0, 0].argmax()) - 1, *boundaries)
        expected_span = result["evidence"]["span"] if result["evidence"] else None
        if actual != expected_span:
            raise ValueError("The normal span did not reproduce recorded inference")
        if actual is not None:
            continue
        forced = token_span(int(scores[0, 0, 1:].argmax()), *boundaries)
        proposed = reply(f, body[slice(*forced)])
        supported = gold["evidence"] is not None
        kind = "supported" if supported else "missing"
        counts[kind + "_null"] += 1
        counts[kind + "_forced_abstention"] += proposed == UNKNOWN
        counts[kind + "_forced_correct_reply"] += proposed == row["expected_utterance"]
        counts[kind + "_forced_incorrect_fact"] += (
            proposed != UNKNOWN and proposed != row["expected_utterance"]
        )
        rows.append(
            {
                "question": q["id"],
                "condition": condition,
                "expected": row["expected_utterance"],
                "best_written_reply": proposed,
                "best_written_span": forced,
            }
        )
    detail = run / "written-alternatives.json"
    write_json(detail, rows)
    write_json(
        ROOT / "results/local-rule-proposals.json",
        {
            "weights": file_hash(weight),
            "audio_trace": file_hash(trace),
            "proposals": file_hash(detail),
            "scores": dict(counts),
            "scope": "Text-only intervention on populated calls. Every normal span reproduced its recorded decision. After an observed null, choose the highest-scoring written sentence with the same request and produce its normal response text.",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    assess(a.run, a.device)
