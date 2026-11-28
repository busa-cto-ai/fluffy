"""Trace crossed reader decisions through the deployed answer grammar and frozen isolated audio."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.admission import file_hash

from .corpus import FIELDS, write_json
from .measure import abstains, tokens
from .voice_text import UNKNOWN, reply


def microphone_scores(folder, bundle):
    score = json.loads((folder / "report.json").read_text())
    if (score["panel"], score["split"], score["recordings"], score["trials"]) != (
        "answerability",
        "development",
        36,
        72,
    ):
        raise ValueError("Unexpected microphone panel")
    if any(file_hash(bundle / (k + ".pt")) != v for k, v in score["weights"].items()):
        raise ValueError("Microphone weights differ from the bundle")
    traces = folder / "traces.jsonl"
    grouped = defaultdict(list)
    for row in map(json.loads, traces.read_text().splitlines()):
        if file_hash(folder / row["wav"]) != row["sha256"]:
            raise ValueError("Replayed audio differs from the scored waveform")
        grouped[row["question"]].append(row)
    pairs = defaultdict(Counter)
    unsupported = []
    for question, revisions in grouped.items():
        first, second = sorted(revisions, key=lambda r: r["expected"]["version"])
        if (first["input_sha256"], first["expected"]["scope"]) != (
            second["input_sha256"],
            second["expected"]["scope"],
        ):
            raise ValueError("Mismatched recording or handbook")
        kind = "supported" if first["expected"]["evidence"] else "missing"
        totals = pairs[kind]
        totals["recordings"] += 1
        for key in (
            "source_correct",
            "span_correct",
            "content_correct",
            "spoken_correct",
        ):
            totals["both_" + key] += all(r[key] for r in revisions)
        for row in revisions:
            if kind == "missing" and not row["spoken_correct"]:
                unsupported.append(
                    {
                        "question": question,
                        "request": row["caller_text"],
                        "version": row["expected"]["version"],
                        "planned": row["result"]["label"],
                        "transcript": row["transcript"],
                    }
                )
    return {
        "trials": score["trials"],
        "recordings": score["recordings"],
        "scores": score["scores"],
        "paired": pairs,
        "unsupported_audio": unsupported,
        "waveform_trace_sha256": file_hash(traces),
    }


def audit(crossed, previous, audio, bundle, out, microphone):
    text = json.loads(crossed.read_text())
    old = json.loads(previous.read_text())
    if (
        text["readers"] != old["readers"]
        or not text["crossed_all_wordings_and_positions"]
    ):
        raise ValueError(
            "The extracted decisions differ from the registered crossed span scores"
        )
    trace = crossed.with_name(crossed.stem + "-traces.json")
    if file_hash(trace) != text["trace_sha256"]:
        raise ValueError("Different decision trace")
    acoustic = json.loads((audio / "report.json").read_text())
    if acoustic["voice_sha256"] != file_hash(bundle / "voice.pt") or acoustic[
        "codec_sha256"
    ] != file_hash(bundle / "mimi.safetensors"):
        raise ValueError("Expected the deployed voice and codec")
    records = {r["text"]: r["conditions"]["generated"] for r in acoustic["phrases"]}
    for r in records.values():
        if file_hash(audio / r["wav"]) != r["sha256"]:
            raise ValueError("Isolated voice waveform differs")
    by_reader = defaultdict(lambda: defaultdict(Counter))
    for r in json.loads(trace.read_text()):
        evidences = r["selections"]
        if [v["extracted"] == v["gold"] for v in evidences] != r["correct"]:
            raise ValueError("Recorded spans disagree with prior correctness labels")
        field = r["field"]
        kind = "supported" if r["supported"] else "missing"
        counts = by_reader[r["reader"]]
        results = Counter(pairs=1, both_exact_spans=int(all(r["correct"])))
        correct_plan = []
        correct_heard = []
        for v in evidences:
            span = v["extracted"]
            plan = reply(field, span["value"] if span else None)
            want = reply(field, v["gold"]["value"] if v["gold"] else None)
            heard = records[plan]["transcript"]
            correct_plan.append(plan == want)
            correct_heard.append(
                abstains(heard) if want == UNKNOWN else tokens(heard) == tokens(want)
            )
            if kind == "missing":
                reason = (
                    "reader_null"
                    if span is None
                    else "unrenderable_span"
                    if plan == UNKNOWN
                    else "unsupported_value"
                )
                results[reason] += 1
                results["isolated_audio_abstentions"] += abstains(heard)
            else:
                results["wrong_value_planned"] += plan != UNKNOWN and plan != want
                results["abstention_planned"] += plan == UNKNOWN
        results.update(
            both_plans_correct=int(all(correct_plan)),
            both_isolated_transcripts_correct=int(all(correct_heard)),
        )
        for group in (kind, kind + "/" + FIELDS[field]):
            counts[group].update(results)
    write_json(
        out,
        {
            "split": "development",
            "scope": "24 fictional handbooks. Known site, day and field. Each handbook is crossed with three status phrasings, two placements and two revisions. Projected audio scores reuse the verified, independently transcribed isolated waveform for each planned answer; no microphone replay is implied.",
            "exact_span_reference": file_hash(previous),
            "decision_trace": file_hash(trace),
            "isolated_speech_report": file_hash(audio / "report.json"),
            "voice_sha256": acoustic["voice_sha256"],
            "distinct_available_waveforms": len(records),
            "readers": dict(by_reader),
            "microphone": microphone_scores(microphone, bundle),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("crossed", "previous", "audio", "bundle", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--microphone", required=True, type=Path)
    a = p.parse_args()
    audit(a.crossed, a.previous, a.audio, a.bundle, a.out, a.microphone)
