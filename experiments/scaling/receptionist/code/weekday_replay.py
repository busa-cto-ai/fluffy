"""Score weekday recognition and the fact actually spoken by the deployed path."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.admission import file_hash

from .corpus import DAYS, FIELDS, ROOT, SERVICES, WORK, write_json
from .listener_review import read
from .paraphrase_audio import replay
from .reasoning_data import BASE
from .weekday_speakers import DESIGN, SPLITS, scripts

PANEL = "weekday-speakers"
ARMS = ("parent", "familiar-final", "varied-final", "localization-localized")


def weights(run, name):
    parent = BASE / "listener.pt"
    if file_hash(parent) != read(DESIGN)["listener_sha256"]:
        raise ValueError("Starting listener changed")
    return parent if name == "parent" else run / name / "listener.pt"


def review(run, fronted=False):
    from .carrier_errors import value_words

    panel = "weekday-fronted" if fronted else PANEL
    expected = {q["id"]: q for q in scripts("fronted" if fronted else "fresh")}
    panels = {}
    summary = {}
    for arm in ARMS:
        dest = run / arm / panel
        report = read(dest / "report.json")
        if report["weights"] != {
            k: file_hash(weights(run, arm) if k == "listener" else BASE / (k + ".pt"))
            for k in ("listener", "retrieval", "reader", "voice")
        }:
            raise ValueError("Wrong components in spoken replay")
        path = dest / "traces.jsonl"
        grouped = defaultdict(dict)
        counts = defaultdict(Counter)
        for line in path.read_text().splitlines():
            r = json.loads(line)
            qid, c = r["question"], r["condition"]
            q = expected[qid]
            if c in grouped[qid] or file_hash(dest / r["wav"]) != r["sha256"]:
                raise ValueError("Repeated trial or changed playout")
            sig = [
                r["input_sha256"],
                r["caller_text"],
                r["expected"],
                r["expected_utterance"],
            ]
            if arm == "parent":
                panels[qid, c] = sig
            elif sig != panels[qid, c]:
                raise ValueError("Handbook, question or target changed")
            grouped[qid][c] = r
        if grouped.keys() != expected.keys():
            raise ValueError("Incomplete caller cohort")
        cycles = defaultdict(list)
        cached_days = (
            {}
            if fronted
            else {
                r["id"]: r["weekday"]
                for r in read(run / f"{arm}-fresh-predictions.json")
            }
        )
        for qid, versions in grouped.items():
            q = expected[qid]
            if (
                set(versions) != {"original", "revised", "empty"}
                or len({r["input_sha256"] for r in versions.values()}) != 1
            ):
                raise ValueError("Expected the same WAV throughout")
            old, new, empty = (versions[k] for k in ("original", "revised", "empty"))
            if old["expected_utterance"] == new["expected_utterance"]:
                raise ValueError("Revision failed to change the target")
            cycles[q["speaker"], q["site"], q["field"]].append(
                (
                    old["result"].get("day") == DAYS[q["day"]],
                    old["spoken_correct"] and new["spoken_correct"],
                )
            )
            for stats in (counts["all"], counts[q["speaker"]]):
                stats["recordings"] += 1
                for key, vocab in (
                    ("site", SERVICES),
                    ("day", DAYS),
                    ("field", FIELDS),
                ):
                    slots = [r["result"].get(key) for r in versions.values()]
                    if len(set(slots)) != 1:
                        raise ValueError("Handbook edits changed the acoustic request")
                    stats[key] += slots[0] == vocab[q[key]]
                if cached_days:
                    stats["cached_matches_streaming_day"] += (
                        old["result"].get("day") == cached_days[qid]
                    )
                stats["both_spoken_values"] += all(
                    value_words(r["transcript"]) == value_words(r["expected_utterance"])
                    for r in (old, new)
                )
                stats["both_sources"] += old["source_correct"] and new["source_correct"]
                stats["both_spans"] += old["span_correct"] and new["span_correct"]
                stats["both_plans"] += old["content_correct"] and new["content_correct"]
                stats["both_spoken"] += old["spoken_correct"] and new["spoken_correct"]
                stats["empty_spoken"] += empty["spoken_correct"]
                stats["single_turn"] += all(
                    r["turn_count"] == 1 for r in versions.values()
                )
        for (voice, _, _), cycle in cycles.items():
            if len(cycle) != len(DAYS):
                raise ValueError("Incomplete five-weekday cycle")
            for stats in (counts["all"], counts[voice]):
                stats["cycles"] += 1
                stats["five_weekdays_correct"] += all(day for day, _ in cycle)
                stats["five_weekdays_both_spoken"] += all(spoken for _, spoken in cycle)
        summary[arm] = {
            "weights": report["weights"],
            "trace": file_hash(path),
            "scores": dict(counts),
        }
    write_json(
        ROOT
        / (
            "results/weekday-fronted-spoken.json"
            if fronted
            else "results/weekday-speakers-spoken.json"
        ),
        summary,
    )


def diagnosis(run, device, arm):
    from .proposal_data import CALLERS
    from .proposal_data import DESIGN as READER_DESIGN

    panel = "proposal-verification"
    prior = Path("runs/receptionist-proposal-verifier-01/parent") / panel
    cfg = read(READER_DESIGN)
    reader = Path(cfg["parent"])
    if file_hash(reader) != cfg["sha256"]:
        raise ValueError("Wrong reader for the previous spoken panel")
    if arm != "summary":
        if arm != "parent":
            replay(
                run,
                arm,
                device,
                weight=reader,
                listener=weights(run, arm),
                panel=panel,
                recordings=48,
            )
        return
    prompts = {r["id"]: r for r in read(WORK / "callers" / CALLERS / "manifest.json")}
    parent = {}
    output = {}
    for name in ARMS:
        dest = prior if name == "parent" else run / name / panel
        trace = dest / "traces.jsonl"
        scores = defaultdict(Counter)
        seen = set()
        components = read(dest / "report.json")["weights"]
        wanted = {
            "reader": reader,
            "voice": BASE / "voice.pt",
            "retrieval": BASE / "retrieval.pt",
            "listener": weights(run, name),
        }
        if components != {k: file_hash(p) for k, p in wanted.items()}:
            raise ValueError("Unexpected weights in prior-cohort replay")
        for r in map(json.loads, trace.read_text().splitlines()):
            q, c = r["question"], r["condition"]
            key = (q, c)
            if (
                key in seen
                or file_hash(dest / r["wav"]) != r["sha256"]
                or prompts[q]["sha256"] != r["input_sha256"]
            ):
                raise ValueError("Repeated trial or inconsistent audio")
            seen.add(key)
            if name == "parent":
                parent[key] = r
            old = parent[key]
            if any(
                r[k] != old[k]
                for k in ("input_sha256", "expected", "expected_utterance")
            ):
                raise ValueError("Unmatched diagnostic replay")
            for s in (scores["all"], scores[prompts[q]["speaker"]]):
                if c == "intact":
                    s["recordings"] += 1
                    s["day_correct"] += (
                        r["result"].get("day") == DAYS[prompts[q]["day"]]
                    )
                if c in ("requested_deleted", "empty"):
                    s[c + "_abstention"] += r["spoken_correct"]
                else:
                    s["supported"] += 1
                    s["supported_spoken"] += r["spoken_correct"]
                    s["gained_spoken"] += (
                        r["spoken_correct"] and not old["spoken_correct"]
                    )
                    s["lost_spoken"] += (
                        old["spoken_correct"] and not r["spoken_correct"]
                    )
        if seen != parent.keys() or len(seen) != 240:
            raise ValueError("Expected all 240 diagnostic calls")
        output[name] = {
            "trace": file_hash(trace),
            "components": components,
            "scores": dict(scores),
        }
    write_json(ROOT / "results/weekday-speakers-diagnostic.json", output)


def check_input(run, device, fronted=False):
    from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber

    from .admission import verify_rows
    from .measure import tokens

    transcribe = load_transcriber(WORK.parent / "whisper-small.en", device)
    totals = defaultdict(Counter)
    details = []
    for part in ("fronted",) if fronted else ("fresh", "calibration"):
        split = SPLITS[part]
        root = WORK / "callers" / split
        rows = read(root / "manifest.json")
        verify_rows(split, "input", rows)
        for r in rows:
            text = transcribe(root / r["wav"])
            words = tokens(text)
            present = [day for day in DAYS if day.lower() in words]
            count = totals[r["speaker"]]
            count["total"] += 1
            count["question_exact"] += words == tokens(r["text"])
            count["weekday_exact"] += present == [DAYS[r["day"]]]
            details.append(
                {
                    "split": split,
                    "speaker": r["speaker"],
                    "id": r["id"],
                    "input": r["sha256"],
                    "expected": r["text"],
                    "transcript": text,
                }
            )
    path = run / (
        "fronted-input-transcripts.json" if fronted else "input-transcripts.json"
    )
    write_json(path, details)
    write_json(
        ROOT
        / (
            "results/weekday-fronted-input.json"
            if fronted
            else "results/weekday-speakers-input.json"
        ),
        {"transcripts": file_hash(path), "by_voice": dict(totals)},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=(*ARMS, "summary", "inputs"))
    p.add_argument("--device", default="cuda")
    panel = p.add_mutually_exclusive_group()
    panel.add_argument("--diagnostic", action="store_true")
    panel.add_argument("--fronted", action="store_true")
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    if a.diagnostic and a.arm != "inputs":
        diagnosis(a.run, a.device, a.arm)
    elif a.arm == "inputs":
        check_input(a.run, a.device, a.fronted)
    elif a.arm == "summary":
        review(a.run, a.fronted)
    else:
        replay(
            a.run,
            a.arm,
            a.device,
            weight=BASE / "reader.pt",
            listener=weights(a.run, a.arm),
            panel="weekday-fronted" if a.fronted else PANEL,
            recordings=90,
            conditions=3,
        )
