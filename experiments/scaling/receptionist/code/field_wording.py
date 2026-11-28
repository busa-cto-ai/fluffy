"""Intervene on status phrases and field names separately in the same confirmation books."""

import argparse
import fcntl
from pathlib import Path

from src.admission import file_hash

from .corpus import ROOT, SERVICES, write_json
from .evidence import SpanPolicy, TextWorker
from .field_authority import DESIGN
from .listener_review import read
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .scope_evaluation import checkpoint
from .scope_support_review import authority
from .weekday_states import load


def rewrite(row, cfg, change_status, change_fields):
    i = row["episode"]
    markers = cfg["fit_status"][i % len(cfg["fit_status"])]
    forms = cfg["fit_fields"][(i // len(cfg["fit_status"])) % len(cfg["fit_fields"])]
    pieces = []
    for line in row["body"].removesuffix(".").split(". "):
        marker, original = line.split(": every weekday, ")
        membership = [
            j
            for pair in cfg["confirmation_status"]
            for j, text in enumerate(pair)
            if text == marker
        ]
        if len(membership) != 1:
            raise ValueError("Ambiguous source status")
        field, value = None, None
        for candidate in cfg["confirmation_fields"]:
            for j, form in enumerate(candidate):
                before, after = form.split("{}")
                if original.startswith(before) and original.endswith(after):
                    field, value = j, original[len(before) : len(original) - len(after)]
        if (
            field is None
            or not value
            or (membership[0] == 0) != bool(row["available"][field])
        ):
            raise ValueError("Rewrite would change the field or its status")
        wording = forms[field].format(value) if change_fields else original
        pieces.append(
            (markers[membership[0]] if change_status else marker)
            + ": every weekday, "
            + wording
        )
    body = ". ".join(pieces) + "."
    updated = []
    for s in row["spans"]:
        if s is None:
            updated.append(None)
        else:
            value = s["value"]
            if body.count(value) != 1:
                raise ValueError("Factual intervention changed a value")
            a = body.index(value)
            updated.append({"value": value, "span": [a, a + len(value)]})
    return body, updated


def evaluate(run, device):
    raw = load(run / "authority-confirmation.pt")["rows"]
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    cfg = read(DESIGN)
    results = {}
    for name, status, fields in (
        ("fresh", False, False),
        ("fit-status", True, False),
        ("fit-fields", False, True),
        ("fit-both", True, True),
    ):
        if name == "fresh":
            rows = raw
        else:
            path = run / ("wording-" + name + ".pt")
            prov = {
                "source": file_hash(run / "authority-confirmation.pt"),
                "design": file_hash(DESIGN),
                "rewriter": file_hash(Path(__file__)),
            }
            if path.exists():
                bank = load(path)
                if bank["provenance"] != prov:
                    raise ValueError("Changed rewritten confirmation")
                rows = bank["rows"]
            else:
                rows = []
                for r in raw:
                    body, spans = rewrite(r, cfg, status, fields)
                    x, g, off = worker.encode(
                        body,
                        SERVICES[r["episode"] % 3].capitalize() + " visitor schedule",
                    )
                    rows.append(
                        {
                            **r,
                            "body": body,
                            "spans": spans,
                            "x": x,
                            "g": g,
                            "offsets": off,
                        }
                    )
                atomic_save({"provenance": prov, "rows": rows}, path)
        for arm in ("context", "admission", "copy"):
            p = checkpoint(run, arm)
            model = SpanPolicy.from_bundle(load(p)).eval().to(device)
            results.setdefault(arm, {"reader": file_hash(p), "panels": {}})["panels"][
                name
            ] = authority(model, rows, device)
    write_json(ROOT / "results/field-authority-wording.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "wording.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        evaluate(a.run, a.device)
