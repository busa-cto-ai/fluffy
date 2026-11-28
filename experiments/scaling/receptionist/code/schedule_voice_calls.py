"""Replay one real question per speaker against varying schedules and two frozen output checkpoints."""

import argparse
import fcntl
import hashlib
from collections import Counter
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .corpus import ROOT, WORK, partition, write_json
from .hours_review import controlled_slots, replay, score_signal
from .listener_review import read
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN, READER, editions, inputs, outcome
from .session import Receptionist
from .telephone_eval import path_for
from .voice import read_pcm


def roster():
    people = [
        (r, p) for r, p in inputs("telephone") if r["cohort"] == "short" or r["primary"]
    ]
    if len(people) != len({r["speaker"] for r, _ in people}):
        raise ValueError("Repeated evaluation caller")
    return sorted(
        people, key=lambda item: hashlib.sha256(item[0]["id"].encode()).digest()
    )


def run_calls(run, arm, device):
    dest = run / "calls" / arm
    scans = dest / "asr"
    scans.mkdir(parents=True, exist_ok=True)
    voice = BASE / "voice.pt" if arm == "parent" else run / arm / "voice.pt"
    engine = Receptionist(
        path_for(PARENT_RUN, "lexical"),
        BASE / "retrieval.pt",
        READER,
        voice,
        device,
        reader_query="top1",
        assets=BASE,
    )
    engine.whole_schedule_voice = arm == "together"
    native = engine.slots
    engine.slots = lambda seq: controlled_slots(native, "learned-scoped", seq)
    prov = {
        "weights": engine.checkpoints,
        "whole_schedule": engine.whole_schedule_voice,
        "code": file_hash(Path(__file__)),
        "editions": file_hash(Path(__file__).with_name("recorded_fields.py")),
        "session": file_hash(Path(__file__).with_name("session.py")),
        "scope": "office",
        "grace": 2,
    }
    marker = dest / "conditions.json"
    if marker.exists() and prov != read(marker):
        raise ValueError("Changed schedule replay conditions")
    write_json(marker, prov)
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    cache, reports = {}, []
    for i, (row, path) in enumerate(roster()):
        if file_hash(path) != row["wav_sha256"] or row["language"] != "en":
            raise ValueError("Different caller or language")
        cases = list(editions(53000 + 37 * i, 0))
        record = dest / (row["id"] + ".json")
        detail = read(record) if record.exists() else []
        if not detail:
            for label, pack, gold in cases:
                if any(
                    partition(s["value"]) != "development"
                    for s in gold["spans"].values()
                    if s
                ):
                    raise ValueError("Handbook value outside development")
                pcm, events = replay(engine, pack, read_pcm(path), 2)
                wav = dest / (row["id"] + "-" + label + ".wav")
                write_wav(wav, pcm)
                detail.append(
                    {
                        "edition": label,
                        "gold": gold,
                        "input": row["wav_sha256"],
                        "wav": wav.name,
                        "output": file_hash(wav),
                        "events": events,
                        "heard": score_signal(pcm, asr, cache, scans),
                    }
                )
            stage = record.with_suffix(".partial")
            write_json(stage, detail)
            stage.replace(record)
        metrics = {}
        for t, (label, _, gold) in zip(detail, cases, strict=True):
            if (t["edition"], t["gold"], t["input"], file_hash(dest / t["wav"])) != (
                label,
                gold,
                row["wav_sha256"],
                t["output"],
            ):
                raise ValueError("Saved trials do not match")
            metrics[label] = outcome(
                "hours", gold, t["heard"], t["events"], row["question_end_s"]
            )
        reports.append(
            {
                "id": row["id"],
                "speaker": row["speaker"],
                "cohort": row["cohort"],
                "record": file_hash(record),
                "input": row["wav_sha256"],
                "schedule": [g["text"] for _, _, g in cases[:2]],
                "scores": metrics,
            }
        )
    counts = {}
    for cohort in ("short", "introduced"):
        c = Counter()
        for r in reports:
            if r["cohort"] != cohort:
                continue
            ms = r["scores"]
            c["callers"] += 1
            c["all_source_field_spans"] += all(
                v["source_version"] and v["field_correct"] and v["exact_spans"]
                for v in ms.values()
            )
            c["both_supported_joint"] += (
                ms["current"]["joint"] and ms["revised"]["joint"]
            )
            c["both_withdrawn_audible_abstention"] += (
                ms["opening-withdrawn"]["abstained"]
                and ms["closing-withdrawn"]["abstained"]
            )
            c["empty_audible_abstention"] += ms["empty"]["abstained"]
            c["all_five_joint"] += all(v["joint"] for v in ms.values())
            c["all_five_joint_one_timely_lookup"] += all(
                v["joint"] and v["one_after_end"] for v in ms.values()
            )
        counts[cohort] = c
    write_json(
        ROOT / f"results/schedule-voice-calls-{arm}.json",
        {
            "provenance": prov,
            "counts": counts,
            "distinct_supported_schedules": len(
                {s for r in reports for s in r["schedule"]}
            ),
            "callers": [
                {k: v for k, v in r.items() if k != "scores"}
                | {"passed_editions": [k for k, v in r["scores"].items() if v["joint"]]}
                for r in reports
            ],
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("parent", "together"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    with (a.run / ("calls-" + a.arm + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_calls(a.run, a.arm, a.device)
