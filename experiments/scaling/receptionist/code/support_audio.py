"""Replay an identical acoustic request under the three support-deletion interventions."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from src.admission import file_hash
from src.context import Pack

from .corpus import ROOT, questions, write_json
from .listener_review import read
from .long_voice import command
from .reasoning_data import BASE
from .reasoning_review import microphone
from .retrieval import catalogue
from .support_deletion import DESIGN, triplets


def cases(split):
    if split != "development":
        raise ValueError("The deletion replay is restricted to development")
    requests = list(questions(split))
    used = set()
    counts = Counter()
    for row in triplets("fresh"):
        if len(used) == 24:
            break
        if counts[row["field"]] == 8:
            continue
        options = [
            q
            for q in requests
            if q["id"] not in used
            and all(q[k] == row[k] for k in ("day", "field", "site"))
        ]
        if not options:
            continue
        counts[row["field"]] += 1
        q = random.Random(f"support-audio/{row['episode']}").choice(options)
        used.add(q["id"])
        pack, answers = catalogue(split, row["episode"], 1)
        source = answers[row["site"]][0]
        for arm, body, span in row["arms"]:
            # Each arm is a separate session. Hold every catalogue attribute fixed.
            docs = [
                dict(d, sections={"entry": body}) if d["id"] == source else d
                for d in pack.docs.values()
            ]
            yield (
                q,
                arm,
                Pack({"scope": pack.scope, "documents": docs}),
                {
                    "source": source,
                    "version": pack.docs[source]["version"],
                    "scope": pack.scope,
                    "evidence": None
                    if span is None
                    else {
                        "span": list(span),
                        "value": body[slice(*span)],
                        "rule": "exception",
                    },
                },
            )
    if len(used) != 24:
        raise ValueError("Incomplete deletion replay roster")


def completed(folder):
    groups = defaultdict(list)
    for r in map(json.loads, (folder / "traces.jsonl").read_text().splitlines()):
        groups[r["question"]].append(r)
    if len(groups) != 24 or any(
        {r["condition"] for r in rows}
        != {"intact", "requested_deleted", "other_deleted"}
        or len(rows) != 3
        or len({r["input_sha256"] for r in rows}) != 1
        for rows in groups.values()
    ):
        raise ValueError("Every recording must cross the same three conditions")
    return {
        k: sum(all(r[k] for r in rows) for rows in groups.values())
        for k in ("source_correct", "span_correct", "content_correct", "spoken_correct")
    }


def assess(run, device, baseline_only):
    parent = Path(read(DESIGN)["reader"])
    panel = "support-deletion"
    previous = run / "baseline" / panel
    with (run / "deletion-replay.log").open("a") as log:
        if not previous.exists():
            previous.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=run) as tmp:
                staged = Path(tmp) / panel
                args = [
                    staged,
                    "--panel",
                    panel,
                    "--reader-query",
                    "top1",
                    "--speech-folder",
                    "speech-meridiem-v2",
                    "--device",
                    device,
                ]
                for k in ("listener", "retrieval", "reader", "voice"):
                    args.extend(
                        ["--" + k, parent if k == "reader" else BASE / (k + ".pt")]
                    )
                command("evaluate", args, log)
                staged.rename(previous)
        scores = read(previous / "report.json")
        if scores["weights"]["reader"] != file_hash(parent) or (
            scores["trials"],
            scores["recordings"],
        ) != (72, 24):
            raise ValueError("Wrong baseline reader or deletion replay")
        if baseline_only:
            return
        report = read(ROOT / "results/support-deletion-fit.json")
        w = Path(report["reader_path"])
        if file_hash(w) != report["reader_sha256"]:
            raise ValueError("Selected reader changed")
        result = microphone(
            run, panel, w, device, log, previous=previous, previous_reader=parent
        )
    write_json(
        ROOT / "results/support-deletion-spoken.json",
        {
            "scope": "24 existing English development caller recordings and 24 fresh books. Each recording is replayed in three independent sessions. Listener, catalogue metadata, voice and codec are fixed.",
            "reader_sha256": file_hash(w),
            "parent_sha256": file_hash(parent),
            "baseline": scores["scores"],
            "comparison": result,
            "complete_triplets": {
                "baseline": completed(previous),
                "challenger": completed(run / panel),
            },
            "traces": {
                str(folder): file_hash(folder / "traces.jsonl")
                for folder in (previous, run / panel)
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--baseline-only", action="store_true")
    a = p.parse_args()
    assess(a.run, a.device, a.baseline_only)
