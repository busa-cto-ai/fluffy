"""Replay recorded requests against the reserved wording pairs using two frozen readers."""

import argparse
import fcntl
import random
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from src.admission import file_hash
from src.context import Pack

from .corpus import ROOT, questions, write_json
from .listener_review import read
from .long_voice import command
from .reasoning_data import BASE
from .reasoning_fit import rate
from .reasoning_review import fresh, microphone, revision_pairs
from .retrieval import catalogue
from .status_alignment_data import DESIGN, passage_pairs


def cases(split):
    yield from paired_calls(
        split, passage_pairs("confirmation"), read(DESIGN)["confirmation"]["markers"]
    )


def paired_calls(split, passages, descriptions):
    if split != "development":
        raise ValueError("The wording transfer recordings are development-only")
    scripts = list(questions(split))
    used = set()
    counts = Counter()
    roster = iter(passages)
    for arms in zip(roster, roster, strict=True):
        ep, rev, group, site, body, targets, *_ = arms[0]
        if rev != 0 or (arms[1][0], arms[1][1]) != (ep, 1):
            raise ValueError("Expected the two revisions of the same handbook")
        markers = descriptions[group]
        suffix = f"({markers[0]})" in body
        # Per wording family and position sample two supported calls and one missing call.
        for supported, limit in ((False, 1), (True, 2)):
            key = (group, suffix, supported)
            if counts[key] >= limit:
                continue
            options = [
                q
                for q in scripts
                if q["site"] == site
                and q["id"] not in used
                and bool(targets[q["day"], q["field"]]) == supported
            ]
            if not options:
                continue
            q = random.Random(f"alignment-audio/{ep}/{supported}").choice(options)
            used.add(q["id"])
            counts[key] += 1
            pack, answers = catalogue(split, ep, 1)
            source, _ = answers[site]
            for _, edition, _, _, text, gold, *_ in arms:
                version = 401 + edition
                docs = [
                    dict(d, version=version, sections={"entry": text})
                    if d["id"] == source
                    else d
                    for d in pack.docs.values()
                ]
                yield (
                    q,
                    ("supported_" if supported else "missing_")
                    + ("second" if edition else "first"),
                    Pack({"scope": pack.scope, "documents": docs}),
                    {
                        "source": source,
                        "version": version,
                        "evidence": gold[q["day"], q["field"]],
                        "scope": pack.scope,
                        "markers": markers,
                        "position": "suffix" if suffix else "prefix",
                    },
                )
            break
    if len(used) != 6 * len(descriptions) or len(counts) != 4 * len(descriptions):
        raise ValueError("The wording-transfer panel is incomplete")


def replay(run, device):
    recipe = read(ROOT / "results/status-alignment-development.json")
    if recipe["selection"] != read(run / "training/selection.json"):
        raise ValueError("Replay and calibration must use the same run")
    parent = Path(
        read(ROOT / "results/reader-rehearsal-development.json")["selection"]["path"]
    )
    reader = Path(recipe["selection"]["path"])
    if (
        file_hash(parent) != recipe["training"]["parent_sha256"]
        or file_hash(reader) != recipe["selection"]["sha256"]
    ):
        raise ValueError("Reader fingerprint changed")
    fallback = reader == parent
    extra = {}
    if fallback:
        # Examine a trained checkpoint even if the calibration rule retained step zero.
        # Apply the same retention-first ranking to nonzero steps before using the panel.
        history = read(run / "training/calibration.json")["history"]

        def rank(row):
            deficit = max(
                max(
                    0,
                    (history[0][k]["supported_exact"] - row[k]["supported_exact"])
                    / row[k]["supported"],
                )
                for k in ("ordinary", "archive")
            )
            result = row["revision"]
            return (
                -deficit,
                rate(result),
                result["supported_exact"] + result["missing_null"],
                -row["step"],
            )

        choice = max(history[1:], key=rank)
        reader = run / "training" / f"reader-{choice['step']:06d}.pt"
        extra["diagnostic_calibration"] = choice
        data = torch.load(reader, map_location="cpu", weights_only=True)
        original = torch.load(parent, map_location="cpu", weights_only=True)["weights"]
        if data["alignment_step"] != choice["step"] or any(
            not torch.equal(data["weights"][k], v) for k, v in original.items()
        ):
            raise ValueError("Expected the trained adapter on frozen rehearsal weights")
        trace = run / "diagnostic-decisions.json"
        extra["confirmation"] = fresh(
            trace,
            run / "confirmation.pt",
            DESIGN,
            {"rehearsal": parent, "aligned": reader},
            device,
        )
        rows = torch.load(run / "confirmation.pt", weights_only=True)["rows"]
        groups = {r["episode"]: r["marker_group"] for r in rows}
        traces = read(trace)
        extra["wording_families"] = [
            {
                "markers": pair,
                "paired": {
                    arm: revision_pairs(
                        [r for r in decisions if groups[r["episode"]] == i]
                    )
                    for arm, decisions in traces.items()
                },
            }
            for i, pair in enumerate(read(DESIGN)["confirmation"]["markers"])
        ]

    old = run / "wording-transfer-rehearsal"
    with (run / "audio.log").open("a") as log:
        if fallback:
            diagnostic = run / "diagnostic"
            diagnostic.mkdir(exist_ok=True)
            extra["existing_audio"] = {
                panel: microphone(
                    diagnostic,
                    panel,
                    reader,
                    device,
                    log,
                    previous=parent.parents[1] / panel,
                    previous_reader=parent,
                )
                for panel in ("answerability", "weekdays")
            }
        if not old.exists():
            with TemporaryDirectory(dir=run) as tmp:
                dest = Path(tmp) / "audio"
                command(
                    "evaluate",
                    [
                        dest,
                        "--panel",
                        "wording-transfer",
                        "--reader-query",
                        "top1",
                        "--speech-folder",
                        "speech-meridiem-v2",
                        "--device",
                        device,
                        "--listener",
                        BASE / "listener.pt",
                        "--retrieval",
                        BASE / "retrieval.pt",
                        "--reader",
                        parent,
                        "--voice",
                        BASE / "voice.pt",
                    ],
                    log,
                )
                dest.rename(old)
        report = microphone(
            run,
            "wording-transfer",
            reader,
            device,
            log,
            previous=old,
            previous_reader=parent,
        )
    if (report["recordings"], report["trials"]) != (36, 72):
        raise ValueError("Expected all 36 recorded questions under both revisions")
    write_json(
        ROOT / "results/status-alignment-audio.json",
        {
            "scope": "Secondary paired acoustic replay on a subset of the wording-confirmation handbooks. Receives microphone waveform and corpus. Both readers use candidate 05's voice. One existing development input voice.",
            "parent_reader_sha256": file_hash(parent),
            "aligned_reader_sha256": file_hash(reader),
            "source_study_sha256": file_hash(
                ROOT / "results/status-alignment-development.json"
            ),
            "parent_trace_sha256": file_hash(old / "traces.jsonl"),
            "trained_checkpoint_is_diagnostic_only": fallback,
            **extra,
            **report,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        replay(a.run, a.device)
