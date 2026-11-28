"""Replay the same caller across two phrasings, two editions and an empty catalog."""

import argparse
import fcntl
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from src.admission import file_hash

from .corpus import write_json
from .listener_review import read
from .long_voice import command
from .paraphrase_data import DESIGN, PREVIOUS
from .reasoning_data import BASE


def endpoints(run):
    previous = read(PREVIOUS)
    start = Path(previous["reader"])
    if file_hash(start) != previous["reader_sha256"]:
        raise ValueError("Starting reader changed")
    return {
        "original": start,
        **{
            f"{arm}-{seed}": run / f"{arm}-{seed}/reader.pt"
            for seed in read(DESIGN)["seeds"]
            for arm in ("supervised", "agreement")
        },
    }


def replay(
    run,
    name,
    device,
    *,
    weight=None,
    panel="paraphrase-agreement",
    recordings=32,
    listener=None,
    conditions=5,
    endpoint_grace_ticks=0,
    completion=None,
):
    weight = weight or endpoints(run)[name]
    components = {n: BASE / (n + ".pt") for n in ("voice", "retrieval")}
    components.update(reader=weight, listener=listener or BASE / "listener.pt")
    expected = {k: file_hash(p) for k, p in components.items()}
    if completion:
        expected["completion"] = file_hash(completion)
    folder = run / name
    folder.mkdir(exist_ok=True)
    dest = folder / ("calls" if panel == "paraphrase-agreement" else panel)
    with dest.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not dest.exists():
            with (
                TemporaryDirectory(dir=folder) as tmp,
                dest.with_suffix(".log").open("a") as log,
            ):
                out = Path(tmp) / "audio"
                args = [
                    out,
                    "--panel",
                    panel,
                    "--reader-query",
                    "top1",
                    "--speech-folder",
                    "speech-meridiem-v2",
                    "--device",
                    device,
                    "--endpoint-grace-ticks",
                    endpoint_grace_ticks,
                ]
                for k, path in components.items():
                    args.extend(["--" + k, path])
                if completion:
                    args.extend(["--completion", completion])
                command("evaluate", args, log)
                out.rename(dest)
    report = read(dest / "report.json")
    if (
        report.get("endpoint_grace_ticks", 0) != endpoint_grace_ticks
        or report["weights"] != expected
        or (
            report["panel"],
            report["recordings"],
            report["trials"],
        )
        != (panel, recordings, conditions * recordings)
    ):
        raise ValueError("Unexpected replay weights or cohort")


def audit(run, paths=None, *, folder_name="calls", expected_counts=None):
    cases = {}
    metrics = {}
    expected_counts = expected_counts or {"supported": 24, "missing": 8}
    for name, weight in (paths or endpoints(run)).items():
        dest = run / name / folder_name
        report = read(dest / "report.json")
        if report["weights"]["reader"] != file_hash(weight):
            raise ValueError("Waveforms scored with the wrong reader")
        traces = [
            json.loads(line)
            for line in (dest / "traces.jsonl").read_text().splitlines()
        ]
        grouped = defaultdict(dict)
        for r in traces:
            question, condition = r["question"], r["condition"]
            if (
                condition in grouped[question]
                or file_hash(dest / r["wav"]) != r["sha256"]
            ):
                raise ValueError("Repeated trial or changed waveform")
            result = r["result"]
            if r["turn_count"] != 1:
                raise ValueError("Expected one completed grounded turn per call")
            signature = [
                r["input_sha256"],
                r["expected"],
                r["expected_utterance"],
                *[
                    result.get(k)
                    for k in (
                        "site",
                        "day",
                        "field",
                        "query",
                        "candidates",
                        "source",
                        "version",
                    )
                ],
            ]
            key = (question, condition)
            if name == "original":
                cases[key] = signature
            elif cases[key] != signature:
                raise ValueError(
                    "Caller, handbook, expected answer or retrieval differed"
                )
            grouped[question][condition] = r
        hits = defaultdict(int)
        for group in grouped.values():
            populated = [
                group[f"view{w}-edition{e}"] for w in range(2) for e in range(2)
            ]
            empty = group["empty"]
            if len(group) != 5 or len({r["input_sha256"] for r in group.values()}) != 1:
                raise ValueError("Each call needs all five evidence conditions")
            original, revised, other, other_revised = [
                r["expected_utterance"] for r in populated
            ]
            present = populated[0]["expected"]["evidence"] is not None
            kind = populated[0]["expected"].get(
                "intervention", "supported" if present else "missing"
            )
            if (
                original != other
                or revised != other_revised
                or any(
                    (r["expected"]["evidence"] is not None) != present
                    for r in populated
                )
                or (kind != "missing") != present
                or (kind in ("supported", "changed")) != (original != revised)
            ):
                raise ValueError("Wording or editions changed the wrong answers")
            hits[kind] += 1
            for metric in (
                "source_correct",
                "span_correct",
                "content_correct",
                "spoken_correct",
            ):
                hits[f"{kind}_all_four_{metric}"] += all(r[metric] for r in populated)
            hits["empty_spoken"] += empty["spoken_correct"]
            hits["empty_source_correct"] += empty["source_correct"]
        if len(grouped) != sum(expected_counts.values()) or any(
            hits[k] != n for k, n in expected_counts.items()
        ):
            raise ValueError("Incomplete or unbalanced caller panel")
        metrics[name] = {
            "scores": dict(hits),
            "trace_sha256": file_hash(dest / "traces.jsonl"),
        }
    if paths is None:
        write_json(run / "audio-summary.json", metrics)
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.arm == "summary":
        audit(a.run)
    else:
        replay(a.run, a.arm, a.device)
