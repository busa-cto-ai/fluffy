"""Trace acoustic field decisions through document selection and recorded speech."""

import argparse
import asyncio
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.admission import file_hash

from .admission import verify_rows
from .carrier_errors import value_words
from .corpus import DAYS, FIELDS, ROOT, SERVICES, WORK, write_json
from .field_fit import DESIGN
from .field_pairs import SPLITS, cases, scripts
from .listener_review import read
from .measure import tokens
from .paraphrase_audio import replay
from .reasoning_data import BASE
from .retrieval import catalogue

PANEL = "field-pairs"
ARMS = ("parent", "short", "long")


def browser_trial(folder, voice):
    from .weekday_duplex import write_trial

    src = WORK / "callers" / SPLITS["paired"]
    available = read(src / "manifest.json")
    # Monday's office has two supported and distinct times in the live catalogue.
    rows = [
        next(
            r
            for r in available
            if (r["site"], r["day"], r["speaker"], r["field"]) == (0, 0, voice, field)
        )
        for field in (0, 1)
    ]
    gold = catalogue("development", 0, 1)[1][0]
    write_trial(folder, src, rows, gold, "field-correction")


def browser(run, arm, device, repeat):
    from .weekday_duplex import audit, replay_browser, trial_name

    grace = read(DESIGN)["endpoint_grace_ticks"]
    output_root = run / "repeat" if repeat else run
    directory = output_root / trial_name(arm, grace, None) / "duplex"
    if not directory.exists():
        asyncio.run(
            replay_browser(
                run,
                arm,
                device,
                endpoint_grace_ticks=grace,
                prepare_trial=browser_trial,
                output_root=output_root,
            )
        )
    for panel in directory.glob("*/panel.json"):
        if read(panel)[0]["name"] != "field-correction":
            raise ValueError("Expected a field correction on the browser clock")
    audit(
        run,
        arm,
        endpoint_grace_ticks=grace,
        study=PANEL + ("-repeat" if repeat else ""),
        output_root=output_root,
    )


def source_check(run, device):
    from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber

    src = WORK / "callers" / SPLITS["paired"]
    rows = read(src / "manifest.json")
    verify_rows(SPLITS["paired"], "input", rows)
    transcribe = load_transcriber(WORK.parent / "whisper-small.en", device)
    checks = {}
    for r in rows:
        heard = transcribe(src / r["wav"])
        recognized = set(tokens(heard)) & set(FIELDS[:2])
        checks[r["id"]] = {
            "transcript": heard,
            "wav": r["sha256"],
            "field_correct": recognized == {FIELDS[r["field"]]},
        }
    write_json(run / "incoming-transcripts.json", checks)


def summarize(run):
    src = WORK / "callers" / SPLITS["paired"]
    rows = read(src / "manifest.json")
    verify_rows(SPLITS["paired"], "input", rows)
    recording = {r["id"]: r for r in rows}
    incoming = read(run / "incoming-transcripts.json")
    if recording.keys() != incoming.keys() or any(
        incoming[k]["wav"] != r["sha256"] for k, r in recording.items()
    ):
        raise ValueError("Incorrect input ASR cohort")
    gold = {
        (q["id"], condition): json.loads(json.dumps(g))
        for q, condition, _, g in cases("development")
    }
    weights = {
        k: file_hash(BASE / (k + ".pt"))
        for k in ("listener", "retrieval", "reader", "voice")
    }
    by_arm = {}
    detail = {}
    # The first previously missed clinic opening in the parent replay.
    example_id = "field-paired-1-0-2-af_sarah-0"
    example = {"question": recording[example_id]["text"], "id": example_id, "arms": {}}
    for arm in ARMS:
        folder = run / arm / PANEL
        report = read(folder / "report.json")
        listener = (
            weights["listener"]
            if arm == "parent"
            else file_hash(run / arm / "listener.pt")
        )
        if (
            report["weights"] != {**weights, "listener": listener}
            or report["endpoint_grace_ticks"] != 2
            or report["trials"] != 300
        ):
            raise ValueError("Mismatched weights, decision time or trial count")
        grouped = defaultdict(dict)
        for line in (folder / "traces.jsonl").read_text().splitlines():
            r = json.loads(line)
            q, cond = r["question"], r["condition"]
            if (
                r["expected"] != gold[q, cond]
                or r["input_sha256"] != recording[q]["sha256"]
                or file_hash(folder / r["wav"]) != r["sha256"]
                or cond in grouped[q]
            ):
                raise ValueError("Changed audio, handbook target or repeated condition")
            grouped[q][cond] = r
        if grouped.keys() != recording.keys() or any(
            set(c) != {"original", "revised", "empty"} for c in grouped.values()
        ):
            raise ValueError("Incomplete matched trial")
        pairs = defaultdict(list)
        metrics = defaultdict(Counter)
        failures = defaultdict(Counter)
        details = {}
        example["arms"][arm] = {
            condition: {
                "field": r["result"]["field"],
                "expected": r["expected_utterance"],
                "heard": r["transcript"],
                "source": r["result"].get("source"),
                "version": r["result"].get("version"),
                "wav": str(folder / r["wav"]),
                "sha256": r["sha256"],
            }
            for condition, r in grouped[example_id].items()
        }
        for q in recording.values():
            qid = q["id"]
            split = "clinic" if q["site"] == 1 else "transfer"
            org, rev, empty = (
                grouped[qid][s] for s in ("original", "revised", "empty")
            )
            observed = [
                tuple(r["result"][k] for k in ("site", "day", "field"))
                for r in (org, rev, empty)
            ]
            if len(set(observed)) != 1:
                raise ValueError("Handbook edit changed acoustic slots")
            wanted = SERVICES[q["site"]], DAYS[q["day"]], FIELDS[q["field"]]
            keys = {
                "site": observed[0][0] == wanted[0],
                "day": observed[0][1] == wanted[1],
                "field": observed[0][2] == wanted[2],
                "one_lookup": all(
                    sum(e["kind"] == "lookup" for e in r["events"]) == 1
                    for r in (org, rev, empty)
                ),
                "both_sources": org["source_correct"] and rev["source_correct"],
                "both_spans": org["span_correct"] and rev["span_correct"],
                "both_plans": org["content_correct"] and rev["content_correct"],
                "both_times": all(
                    value_words(r["transcript"]) == value_words(r["expected_utterance"])
                    for r in (org, rev)
                ),
                "both_sentences": org["spoken_correct"] and rev["spoken_correct"],
                "empty_abstention": empty["spoken_correct"],
            }
            m = metrics[split]
            m["recordings"] += 1
            m.update(keys)
            m[wanted[2] + "_correct"] += keys["field"]
            for r in (org, rev):
                if not r["spoken_correct"]:
                    first = next(
                        (k for k in ("site", "day", "field") if not keys[k]), None
                    )
                    if first is None:
                        first = next(
                            (
                                k
                                for k in (
                                    "source_correct",
                                    "span_correct",
                                    "content_correct",
                                )
                                if not r[k]
                            ),
                            "spoken",
                        )
                    failures[split][first] += 1
            details[qid] = {"slots": observed[0], "scores": keys}
            pairs[split, q["site"], q["day"], q["speaker"], q["family"]].append(
                (q, org, rev, keys)
            )
        for (split, *_), pair in pairs.items():
            if {p[0]["field"] for p in pair} != {0, 1} or len(pair) != 2:
                raise ValueError("Expected two matched fields")
            times = set()
            for edition in (1, 2):
                if (
                    len(
                        {
                            (
                                row[edition]["expected"]["scope"],
                                row[edition]["expected"]["source"],
                                row[edition]["expected"]["version"],
                            )
                            for row in pair
                        }
                    )
                    != 1
                ):
                    raise ValueError(
                        "The open and close requests received different books"
                    )
                times.update(
                    row[edition]["expected"]["evidence"]["value"] for row in pair
                )
            if len(times) != 4:
                raise ValueError("A field swap or revision could be inaudible")
            m = metrics[split]
            m["field_pairs"] += 1
            m["both_fields"] += all(row[3]["field"] for row in pair)
            m["all_four_times"] += all(row[3]["both_times"] for row in pair)
            m["all_four_sentences"] += all(row[3]["both_sentences"] for row in pair)
        by_arm[arm] = {
            "scores": metrics,
            "first_discrepancy_per_missed_sentence": failures,
            "trace": file_hash(folder / "traces.jsonl"),
            "weights": report["weights"],
        }
        detail[arm] = details
    for arm in ("short", "long"):
        changes = defaultdict(Counter)
        for qid, r in detail[arm].items():
            ref = detail["parent"][qid]
            if ref["slots"][:2] != r["slots"][:2]:
                raise ValueError("Field readout changed another acoustic slot")
            m = changes["clinic" if recording[qid]["site"] == 1 else "transfer"]
            for k in ("field", "both_times", "both_sentences"):
                a, b = ref["scores"][k], r["scores"][k]
                m[k + "_gains"] += b and not a
                m[k + "_losses"] += a and not b
        by_arm[arm]["changes_from_parent"] = changes
    write_json(run / "field-decisions.json", detail)
    write_json(
        ROOT / "results/field-pairs-spoken.json",
        {
            "arms": by_arm,
            "input_field_asr": {
                "correct": sum(r["field_correct"] for r in incoming.values()),
                "total": len(incoming),
                "trace": file_hash(run / "incoming-transcripts.json"),
            },
            "decisions": file_hash(run / "field-decisions.json"),
            "example": example,
            "design": file_hash(DESIGN),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("action", choices=(*ARMS, "inputs", "summary", "browser"))
    p.add_argument(
        "--arm",
        choices=ARMS,
        default="parent",
        help="Listener for a paced browser correction.",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--repeat", action="store_true", help="Record a separate browser timing repeat."
    )
    a = p.parse_args()
    a.run.mkdir(exist_ok=True, parents=True)
    if a.action == "inputs":
        source_check(a.run, a.device)
    elif a.action == "summary":
        summarize(a.run)
    elif a.action == "browser":
        browser(a.run, a.arm, a.device, a.repeat)
    else:
        replay(
            a.run,
            a.action,
            a.device,
            weight=BASE / "reader.pt",
            panel=PANEL,
            listener=(BASE if a.action == "parent" else a.run / a.action)
            / "listener.pt",
            recordings=len(list(scripts("paired"))),
            conditions=3,
            endpoint_grace_ticks=read(DESIGN)["endpoint_grace_ticks"],
        )
