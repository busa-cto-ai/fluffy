"""Score the proposed-span decision through actual retrieval, playout and transcription."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.admission import file_hash

from .corpus import DAYS, FIELDS, ROOT, SERVICES, WORK, write_json
from .listener_review import read
from .paraphrase_audio import replay
from .proposal_data import CALLERS, CONDITIONS, DESIGN, panel_books
from .voice_text import UNKNOWN

PANEL = "proposal-verification"


def summarize(run, weights):
    expected = {q["id"]: q for _, pair in panel_books() for q in pair}
    signatures = {}
    arms = {}
    script_baseline = {}
    for arm, weight in weights.items():
        folder = run / arm / PANEL
        path = folder / "traces.jsonl"
        report = read(folder / "report.json")
        if report["weights"]["reader"] != file_hash(weight):
            raise ValueError("Different reader checkpoint")
        grouped = defaultdict(dict)
        counts = Counter()
        voice_counts = defaultdict(Counter)
        for r in map(json.loads, path.read_text().splitlines()):
            qid, c = r["question"], r["condition"]
            q = expected[qid]
            if c in grouped[qid] or file_hash(folder / r["wav"]) != r["sha256"]:
                raise ValueError("Repeated condition or changed audio")
            grouped[qid][c] = r
            decision = r["result"]
            signature = [
                r["input_sha256"],
                r["expected"],
                r["expected_utterance"],
                *[
                    decision.get(k)
                    for k in (
                        "site",
                        "day",
                        "field",
                        "query",
                        "source",
                        "version",
                        "candidates",
                    )
                ],
            ]
            if arm == "parent":
                signatures[qid, c] = signature
            elif signature != signatures[qid, c]:
                raise ValueError(
                    "Input, supervision or retrieval decision changed between readers"
                )
            supported = r["expected"]["evidence"] is not None
            request_ok = all(
                decision.get(k) == vocab[q[k]]
                for k, vocab in (("site", SERVICES), ("day", DAYS), ("field", FIELDS))
            )
            for cohort in (counts, voice_counts[q["speaker"]]):
                cohort["calls"] += 1
                cohort["one_completed_turn"] += r["turn_count"] == 1
                cohort["request_correct"] += request_ok
                cohort["source_correct"] += r["source_correct"]
                cohort[c + "_spoken_correct"] += r["spoken_correct"]
                if c != "empty":
                    cohort["populated_source_correct"] += r["source_correct"]
                if supported:
                    cohort["supported"] += 1
                    cohort["supported_span_correct"] += r["span_correct"]
                    cohort["supported_correct_planned"] += r["content_correct"]
                    cohort["supported_correct_spoken"] += r["spoken_correct"]
                    cohort[
                        "supported_correct_spoken_with_correct_request_and_source"
                    ] += r["spoken_correct"] and request_ok and r["source_correct"]
                    cohort["supported_with_correct_request_and_source"] += (
                        request_ok and r["source_correct"]
                    )
                    cohort["supported_wrong_fact_planned"] += decision.get(
                        "label"
                    ) not in (None, UNKNOWN, r["expected_utterance"])
                else:
                    cohort[c + "_wrong_fact_planned"] += decision.get("label") not in (
                        None,
                        UNKNOWN,
                    )
        if grouped.keys() != expected.keys():
            raise ValueError("Incomplete recording cohort")
        for qid, batch in grouped.items():
            if (
                set(batch) != {*CONDITIONS, "empty"}
                or len({r["input_sha256"] for r in batch.values()}) != 1
            ):
                raise ValueError("Incomplete matched interventions")
            passed = all(batch[c]["spoken_correct"] for c in CONDITIONS)
            counts["all_four_spoken"] += passed
            voice_counts[expected[qid]["speaker"]]["all_four_spoken"] += passed
        script_scores = defaultdict(lambda: [0, 0, 0])
        for qid, batch in grouped.items():
            score = script_scores[expected[qid]["text"]]
            score[0] += sum(
                batch[c]["spoken_correct"]
                for c in ("intact", "revised", "other_deleted")
            )
            score[1] += batch["requested_deleted"]["spoken_correct"]
            score[2] += all(batch[c]["spoken_correct"] for c in CONDITIONS)
        if arm == "parent":
            script_baseline = dict(script_scores)
        from random import Random

        rng = Random(6982)
        deltas = [
            [v - base for v, base in zip(s, script_baseline[k], strict=True)]
            for k, s in sorted(script_scores.items())
        ]
        draws = [
            list(map(sum, zip(*rng.choices(deltas, k=len(deltas)), strict=True)))
            for _ in range(4000)
        ]
        intervals = {
            k: [sorted(d[j] for d in draws)[i] for i in (100, 3899)]
            for j, k in enumerate(
                ("supported_spoken", "deleted_spoken_abstention", "all_four_spoken")
            )
        }
        arms[arm] = {
            "difference_from_parent_paired_script_bootstrap_95": intervals,
            "weights": report["weights"],
            "trace": file_hash(path),
            "scores": dict(counts),
            "by_caller": {k: dict(v) for k, v in voice_counts.items()},
        }
    write_json(
        ROOT / "results/proposal-verification-spoken.json",
        {
            "design": file_hash(DESIGN),
            "admission": file_hash(
                ROOT.parents[2] / "datasets/receptionist-v1" / (CALLERS + ".jsonl")
            ),
            "recordings": len(expected),
            "scripts": len({q["text"] for q in expected.values()}),
            "arms": arms,
        },
    )


def previous_summary(run, weights):
    # These development questions motivated the verifier and are reported separately.
    folder = Path(read(DESIGN)["parent"]).parent
    panel = "local-rule-revision"
    expected_trace = read(ROOT / "results/local-rule-proposals.json")["audio_trace"]
    parent_path = folder / panel / "traces.jsonl"
    if file_hash(parent_path) != expected_trace:
        raise ValueError("The diagnostic cohort changed")

    def rows(path):
        return {
            (r["question"], r["condition"]): r
            for r in map(json.loads, path.read_text().splitlines())
        }

    original = rows(parent_path)
    results = {}
    for arm, weight in weights.items():
        dest = (folder if arm == "parent" else run / arm) / panel
        trace = dest / "traces.jsonl"
        if read(dest / "report.json")["weights"]["reader"] != file_hash(weight):
            raise ValueError("Reader checkpoint disagrees with the trace")
        current = rows(trace)
        if original.keys() != current.keys() or len(current) != 120:
            raise ValueError("Incomplete partial revision cohort")
        n = Counter()
        for key, r in current.items():
            base = original[key]
            if (
                file_hash(dest / r["wav"]) != r["sha256"]
                or any(
                    r[k] != base[k]
                    for k in ("input_sha256", "expected", "expected_utterance")
                )
                or any(
                    r["result"].get(k) != base["result"].get(k)
                    for k in (
                        "source",
                        "version",
                        "day",
                        "field",
                        "query",
                        "candidates",
                    )
                )
            ):
                raise ValueError("Changed stimuli, retrieval or playback")
            if key[1] == "empty":
                n["empty_spoken_abstention"] += r["spoken_correct"]
                continue
            supported = r["expected"]["evidence"] is not None
            if supported:
                n["supported_spoken_correct"] += r["spoken_correct"]
                n["supported_wrong_fact_planned"] += r["result"]["label"] not in (
                    UNKNOWN,
                    r["expected_utterance"],
                )
                if base["result"]["evidence"] is None:
                    n["parent_false_null"] += 1
                    n["recovered_spoken"] += r["spoken_correct"]
                    n["new_wrong_fact_on_parent_false_null"] += r["result"][
                        "label"
                    ] not in (UNKNOWN, r["expected_utterance"])
            else:
                n["missing_spoken_abstention"] += r["spoken_correct"]
        results[arm] = {"trace": file_hash(trace), "counts": dict(n)}
    write_json(ROOT / "results/proposal-verification-previous.json", results)


def input_asr(run, device):
    from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber

    from .measure import tokens

    root = WORK / "callers" / CALLERS
    callers = read(root / "manifest.json")
    path = run / "parent" / PANEL / "traces.jsonl"
    calls = {
        r["question"]: r
        for r in map(json.loads, path.read_text().splitlines())
        if r["condition"] == "intact"
    }
    transcribe = load_transcriber(WORK.parent / "whisper-small.en", device)
    states = defaultdict(Counter)
    details = []
    for q in callers:
        wav = root / q["wav"]
        row = calls[q["id"]]
        if file_hash(wav) != q["sha256"] or row["input_sha256"] != q["sha256"]:
            raise ValueError("Wrong caller for acoustic diagnosis")
        transcript = transcribe(wav)
        words = tokens(transcript)
        days = [d for d in DAYS if d.lower() in words]
        state = states[q["speaker"]]
        state["recordings"] += 1
        state["asr_exact_question"] += words == tokens(q["text"])
        state["asr_correct_weekday"] += days == [DAYS[q["day"]]]
        decision = row["result"]
        for k, vocab in (("site", SERVICES), ("day", DAYS), ("field", FIELDS)):
            state["listener_correct_" + k] += decision.get(k) == vocab[q[k]]
        details.append(
            {
                "question": q["id"],
                "waveform": q["sha256"],
                "transcript": transcript,
                "expected_day": DAYS[q["day"]],
                "listener_day": decision.get("day"),
            }
        )
    out = run / "input-transcripts.json"
    write_json(out, details)
    write_json(
        ROOT / "results/proposal-verification-callers.json",
        {
            "trace": file_hash(path),
            "transcripts": file_hash(out),
            "scores": {k: dict(v) for k, v in states.items()},
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument(
        "arm", choices=("parent", "confidence", "span", "summary", "callers")
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--previous", action="store_true")
    a = p.parse_args()
    cfg = read(DESIGN)
    paths = {
        "parent": Path(cfg["parent"]),
        **{n: a.run / n / "reader.pt" for n in cfg["arms"]},
    }
    if file_hash(paths["parent"]) != cfg["sha256"]:
        raise ValueError("Parent checkpoint changed")
    if a.arm == "callers":
        input_asr(a.run, a.device)
    elif a.arm == "summary":
        if a.previous:
            previous_summary(a.run, paths)
        else:
            summarize(a.run, paths)
    elif a.previous:
        if a.arm != "parent":
            replay(
                a.run,
                a.arm,
                a.device,
                weight=paths[a.arm],
                panel="local-rule-revision",
                recordings=24,
            )
    else:
        replay(a.run, a.arm, a.device, weight=paths[a.arm], panel=PANEL, recordings=48)
