"""Intervene on notice wording and field wording independently in the frozen reader."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import ROOT, SERVICES, write_json
from .evidence import SpanPolicy, TextWorker
from .field_binding_data import CONFIG
from .listener_review import read
from .placement_data import DESIGN, books, layouts
from .reasoning_data import BASE
from .weekday_states import load

MODES = ("unchanged", "familiar-status", "familiar-field", "both")


def rewrite(row, rules, mode):
    lines = []
    for j, line in zip(
        row["order"], row["body"].removesuffix(".").split(". "), strict=True
    ):
        suffix = line.startswith("Every weekday, ")
        if suffix:
            fact, status = (
                line.removeprefix("Every weekday, ").removesuffix(")").split(" (")
            )
        else:
            status, fact = line.split(": every weekday, ")
        if mode in ("familiar-status", "both"):
            status = rules["status"][0][int(not row["current"][j])]
        if mode in ("familiar-field", "both"):
            fact = rules["fields"][1][j].format(row["values"][j])
        lines.append(
            f"Every weekday, {fact} ({status})"
            if suffix
            else f"{status}: every weekday, {fact}"
        )
    return row | {"body": ". ".join(lines) + "."}


@torch.inference_mode()
def audit(run, device):
    written = read(ROOT / "results/authority-placement-written.json")
    source = run / "field-decisions.json"
    reader = run / "paired/reader.pt"
    if (
        file_hash(source) != written["decisions"]
        or file_hash(reader) != written["readers"]["paired"]
    ):
        raise ValueError("Different paired reader or development decisions")
    archived = {
        (r["panel"], r["book"], r["edit"], r["layout"]): r for r in read(source)
    }
    design, rules = read(DESIGN), read(CONFIG)
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    model = SpanPolicy.from_bundle(load(reader)).eval()
    days, fields = torch.eye(5)[:, None, None], torch.eye(3)[:, None, None]
    summary = {}
    for ix, panel in enumerate(("novel", "reserved"), 1):
        count = design["books_per_development_family"]
        scores = {mode: Counter() for mode in MODES}
        for row in books(panel, design["development_start"] + ix * count, count):
            for mode in MODES:
                for layout, body, full in layouts(rewrite(row, rules, mode)):
                    gold = [
                        s if active else None
                        for s, active in zip(full, row["current"], strict=True)
                    ]
                    if mode == "unchanged":
                        r = archived[panel, row["episode"], row["edit"], layout]
                        if (
                            r["gold"] != gold
                            or r["body_sha256"]
                            != hashlib.sha256(body.encode()).hexdigest()
                        ):
                            raise ValueError(
                                "Wording intervention changed source facts"
                            )
                        predicted = r["predicted"]["paired"]
                    else:
                        title = (
                            SERVICES[row["episode"] % 3].capitalize()
                            + " visitor schedule"
                        )
                        x, g, off = worker.encode(body, title)
                        bank = model.publish(x.float()[None], g[None])
                        predicted = [
                            model.extract(bank, days[row["day"]], f, body, off)
                            for f in fields
                        ]
                    scores[mode].update(
                        bodies=1,
                        exact=int(predicted == gold),
                        current=sum(s is not None for s in gold),
                        current_exact=sum(
                            p == s and s is not None
                            for p, s in zip(predicted, gold, strict=True)
                        ),
                        withdrawn=sum(s is None for s in gold),
                        withdrawn_returned=sum(
                            p is not None and s is None
                            for p, s in zip(predicted, gold, strict=True)
                        ),
                    )
        summary[panel] = scores
    write_json(
        ROOT / "results/authority-placement-wording.json",
        {
            "source": file_hash(source),
            "reader": file_hash(reader),
            "audit": file_hash(Path(__file__)),
            "familiar_status": rules["status"][0],
            "familiar_fields": rules["fields"][1],
            "scores": summary,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    audit(a.run, a.device)
