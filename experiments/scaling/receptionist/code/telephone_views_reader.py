"""Check weekday invariance and authority-marker placement on the same retrieved schedules."""

import argparse
import hashlib
import re
from collections import Counter
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import DAYS, FIELDS, ROOT, SERVICES, write_json
from .governing_audio import replacement
from .listener_review import read
from .reasoning_data import BASE
from .recorded_fields import READER
from .session import Receptionist
from .telephone_views_eval import panels, weight


def flip(line):
    front = re.fullmatch(r"([^:()]+): every weekday, (.+)", line)
    if front:
        status, fact = front.groups()
        return f"Every weekday, {fact} ({status})"
    back = re.fullmatch(r"Every weekday, ([^()]+) \(([^()]+)\)", line)
    if not back:
        raise ValueError("Unrecognized authority clause")
    fact, status = back.groups()
    return f"{status}: every weekday, {fact}"


def move_status(pack, gold):
    body = pack.docs[gold["source"]]["sections"]["entry"]
    lines = body.removesuffix(".").split(". ")
    if len(lines) != 3:
        raise ValueError("Unexpected handbook structure")
    changed = ". ".join(flip(s) for s in lines) + "."
    if ". ".join(flip(flip(s)) for s in lines) + "." != body:
        raise ValueError("Moving the status changed content")
    spans = {}
    for field, span in gold["spans"].items():
        if span is None:
            spans[field] = None
            continue
        a, b = span["span"]
        value = span["value"]
        if body[a:b] != value or changed.count(value) != 1:
            raise ValueError("Unmatched source value")
        start = changed.index(value)
        spans[field] = {"value": value, "span": [start, start + len(value)]}
    revised = gold | {"version": gold["version"] + 100, "spans": spans}
    return replacement(pack, revised, changed, revised["version"]), revised


@torch.inference_mode()
def run_study(run, device):
    source = ROOT / "results/telephone-views-calls-field-oracle.json"
    oracle = read(source)
    trace_hash = {r["id"]: r["trace"] for r in oracle["callers"]}
    engine = Receptionist(
        weight(run, "field-oracle"),
        BASE / "retrieval.pt",
        READER,
        device=device,
        reader_query="top1",
        assets=BASE,
    )
    if any(
        v != oracle["provenance"]["weights"][k] for k, v in engine.checkpoints.items()
    ):
        raise ValueError("Original pipeline weights differ")
    office = torch.eye(len(SERVICES), device=device)[:1]
    days = torch.eye(len(DAYS), device=device)
    fields = torch.eye(len(FIELDS), device=device)
    totals = {"original": Counter(), "moved": Counter()}
    placement = Counter()
    rows = []
    for _, row, _, cases, _ in panels(True):
        trace = run / "calls/field-oracle/telephone" / row["id"] / "editions.json"
        if file_hash(trace) != trace_hash[row["id"]]:
            raise ValueError("Different field-oracle audio trace")
        for (edit, pack, gold), trial in zip(cases, read(trace), strict=True):
            if edit == "empty":
                continue
            (event,) = [e for e in trial["events"] if e["kind"] == "grounded"]
            by_layout = {}
            variants = {"original": (pack, gold), "moved": move_status(pack, gold)}
            for name, (handbook, ref) in variants.items():
                passage, lookup = engine.tools.lookup(handbook, office)
                if passage is None or (lookup["source"], lookup["version"]) != (
                    ref["source"],
                    ref["version"],
                ):
                    raise ValueError("Different READ binding")
                x, g, offsets = engine.text.encode(
                    passage.text, title=passage.row.title, section=passage.section
                )
                bank = engine.reader.publish(
                    x.float().to(device)[None], g.to(device)[None]
                )
                guesses = {}
                for j, day in enumerate(DAYS):
                    guesses[day] = {
                        field: engine.reader.extract(
                            bank,
                            days[j][None, None],
                            fields[i][None, None],
                            passage.text,
                            offsets,
                        )
                        for i, field in enumerate(FIELDS[:2])
                    }
                if (
                    name == "original"
                    and guesses[event["day"]] != event["field_evidence"]
                ):
                    raise ValueError(
                        "The isolated reader disagrees with real caller replay"
                    )
                c = totals[name]
                c["bodies"] += 1
                c["all_weekdays_exact"] += all(
                    v == ref["spans"] for v in guesses.values()
                )
                c["same_spans_across_week"] += all(
                    v == guesses[DAYS[0]] for v in guesses.values()
                )
                for v in guesses.values():
                    c["weekday_queries"] += 1
                    c["exact"] += v == ref["spans"]
                    c["withdrawn_field_returned"] += any(
                        v[f] is not None and ref["spans"][f] is None for f in v
                    )
                by_layout[name] = {
                    "source": ref["source"],
                    "version": ref["version"],
                    "body": hashlib.sha256(passage.text.encode()).hexdigest(),
                    "gold": ref["spans"],
                    "days": guesses,
                }
            for day in DAYS:
                old, new = (v["days"][day] == v["gold"] for v in by_layout.values())
                placement["queries"] += 1
                placement["gained"] += new and not old
                placement["lost"] += old and not new
            rows.append(
                {
                    "caller": row["id"],
                    "edit": edit,
                    "spoken_query_day": event["day"],
                    "layouts": by_layout,
                }
            )
    dest = run / "reader-weekdays.json"
    write_json(dest, rows)
    write_json(
        ROOT / "results/telephone-views-reader.json",
        {
            "oracle": file_hash(source),
            "weights": engine.checkpoints,
            "code": file_hash(Path(__file__)),
            "scores": totals,
            "paired_placement": placement,
            "rows": file_hash(dest),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    run_study(a.run, a.device)
