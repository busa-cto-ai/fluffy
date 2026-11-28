"""Separate clock formatting, table-row boundaries and day selection after the transfer test."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import DAYS, ROOT, write_json
from .evidence import SpanPolicy, TextWorker
from .listener_review import read
from .reasoning_data import BASE
from .service_notices import MANIFEST, panel
from .voice_text import reply
from .weekday_states import load


def layout(row, mode):
    body, span = row["body"], row["span"]
    if mode == "published":
        return body, span
    if mode == "delimit_rows":
        # Add a sentence boundary at every row. All clock occurrences remain present.
        new_body = body.replace("\n", ".\n")
        shift = body.count("\n", 0, span["span"][0]) if span else 0
    elif mode == "requested_row":
        # The two tables have exactly one line beginning with each requested weekday.
        lines = [
            line
            for line in body.splitlines()
            if line.split()[0].rstrip(":") == DAYS[row["day"]]
        ]
        if len(lines) != 1:
            raise ValueError("Expected a single labeled weekday row")
        new_body = lines[0]
        shift = -body.index(new_body)
    else:
        raise ValueError(mode)
    adjusted = (
        {"span": [p + shift for p in span["span"]], "value": span["value"]}
        if span
        else None
    )
    if adjusted and new_body[slice(*adjusted["span"])] != adjusted["value"]:
        raise ValueError("Table intervention moved the annotated clock")
    return new_body, adjusted


@torch.inference_mode()
def evaluate(run, device):
    reader = run / "mixed-37/reader.pt"
    model = SpanPolicy.from_bundle(load(reader)).eval()
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    days, fields = torch.eye(5)[:, None, None], torch.eye(3)[:, None, None]
    prev = run / "written-evaluation.json"
    if file_hash(prev) != read(ROOT / "results/mixed-notices-written.json")["traces"]:
        raise ValueError("Primary evaluation has changed")
    prior = {
        (r["document"], r["view"], r["day"], r["field"]): r["prediction"]
        for r in read(prev)["published"]
        if r["arm"] == "mixed-37"
    }
    counts = defaultdict(lambda: defaultdict(Counter))
    traces = []
    for r, _ in panel():
        if "\n" not in r["body"]:
            continue
        for mode in ("published", "delimit_rows", "requested_row"):
            body, gold = layout(r, mode)
            x, g, off = worker.encode(body, r["title"])
            bank = model.publish(x.float()[None], g[None])
            f = r["field"]
            pred = model.extract(bank, days[r["day"]], fields[f], body, off)
            if (
                mode == "published"
                and pred != prior[r["document"], r["view"], r["day"], f]
            ):
                raise ValueError("Published table prediction changed")
            phrase = reply(f, pred["value"] if pred else None)
            supported = gold is not None
            counts[r["view"]][mode].update(
                questions=1,
                supported=supported,
                exact=pred == gold,
                supported_exact=supported and pred == gold,
                supported_plan=supported and phrase == reply(f, r["value"]),
                unsupported_numeric=not supported and phrase != reply(f, None),
            )
            traces.append(
                {
                    "document": r["document"],
                    "view": r["view"],
                    "mode": mode,
                    "day": r["day"],
                    "field": f,
                    "gold": gold,
                    "predicted": pred,
                    "groups": len(g.unique()),
                }
            )
    dest = run / "public-table-layout.json"
    write_json(dest, traces)
    write_json(
        ROOT / "results/mixed-notices-table-layout.json",
        {
            "scores": counts,
            "reader": file_hash(reader),
            "code": file_hash(Path(__file__)),
            "manifest": file_hash(MANIFEST),
            "primary": file_hash(prev),
            "traces": file_hash(dest),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    evaluate(a.run, a.device)
