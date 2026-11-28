"""Observe accepted and withheld handbook actions and actual playout on one browser clock."""

import argparse
import asyncio
import fcntl
import hashlib
from pathlib import Path

import numpy as np

from experiments.phase_b.b1_speech.code.build import write_wav
from src.admission import file_hash
from src.codec import FRAME, RATE

from .corpus import ROOT, WORK, write_json
from .hours_review import controlled_slots
from .listener_review import read
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN, PUBLIC, READER, editions, outcome
from .schedule_gate import enable
from .serve import handbook_app
from .telephone_eval import FRESH, path_for
from .voice import read_pcm
from .weekday_duplex import replay_browser, trial_name


async def paced(run, arm, device):
    source = read(PUBLIC)["rows"]
    path = WORK / "recorded-fields/dstc11"
    people = {r["id"]: (r, path / r["wav"]) for r in source}
    human = next(r for r in read(FRESH)["rows"] if r["primary"])
    people["human"] = (
        human | {"field": "hours"},
        WORK / "human-fields/clips" / (human["id"] + ".wav"),
    )
    order = ("1506", "human", "448", "2315")
    # Use the second, updated value pair from the same independent five-edition study.
    _, pack, gold = list(editions(12000, 0))[1]
    gate = run / "action" / arm / "gate.pt"

    def service(engine, traces, *, endpoint_grace_ticks):
        if arm != "always":
            enable(engine, gate)
        native = engine.slots
        engine.slots = lambda seq: controlled_slots(native, "learned-scoped", seq)
        return handbook_app(
            engine,
            traces,
            {"current": pack},
            ("Current office schedule",),
            "Ask about the schedule or speak about something unrelated.",
            endpoint_grace_ticks,
        )

    def prepare(dest, _):
        clips = []
        ranges = []
        hashes = []
        start = 6 * FRAME
        for key in order:
            row, p = people[key]
            if file_hash(p) != row["wav_sha256"]:
                raise ValueError("Caller changed")
            pcm = read_pcm(p)
            clips.append(pcm)
            ranges.append((start, start + len(pcm)))
            hashes.append(hashlib.sha256(pcm.tobytes()).hexdigest())
            start += ((len(pcm) + 7 * RATE + FRAME - 1) // FRAME) * FRAME
        signal = np.zeros(start, dtype="<i2")
        for (a, b), pcm in zip(ranges, clips, strict=True):
            signal[a:b] = pcm
        write_wav(dest / "action.wav", signal)
        write_json(
            dest / "panel.json",
            [
                {
                    "name": "action",
                    "profile": "current",
                    "frames": len(signal) // FRAME,
                    "question_ranges": ranges,
                    "capture_hashes": hashes,
                    "expected": [
                        gold["text"] if key in ("human", "448") else "" for key in order
                    ],
                }
            ],
        )

    root = run / "action-browser" / arm
    folder = root / trial_name("lexical", 2, None) / "duplex"
    if not folder.exists():
        await replay_browser(
            PARENT_RUN,
            "lexical",
            device,
            endpoint_grace_ticks=2,
            reader=READER,
            output_root=root,
            prepare_trial=prepare,
            make_service=service,
            speakers=("sequence",),
        )
    dest = folder / "sequence"
    result = read(dest / "score.json")
    browser = result["browser"]
    (panel,) = read(dest / "panel.json")
    trace_dir = folder / "traces" / browser["session"]
    trace = read(trace_dir / "trace.json")
    checks = {
        k: file_hash(v)
        for k, v in {
            "listener": path_for(PARENT_RUN, "lexical"),
            "retrieval": BASE / "retrieval.pt",
            "reader": READER,
            "voice": BASE / "voice.pt",
        }.items()
    }
    if arm != "always":
        checks["schedule_gate"] = file_hash(gate)
    if (
        checks != browser["grounding_checkpoints"]
        or browser["captured_question_sha256"] != panel["capture_hashes"]
    ):
        raise ValueError("Browser checkpoint or microphone mismatch")
    playout = read_pcm(trace_dir / "playout.wav")
    starts = [r[0] // FRAME for r in panel["question_ranges"]] + [browser["frames"]]
    records = []
    for i, key in enumerate(order):
        a, b = starts[i : i + 2]
        events = [e for e in trace["events"] if a <= e["tick"] < b]
        clips = [r for r in result["played"] if a <= r["first_tick"] < b]
        heard = " ".join(c["heard"] for c in clips)
        scores = outcome(people[key][0]["field"], gold, heard, events)
        records.append(
            {
                "id": key,
                "input": people[key][0]["wav_sha256"],
                "heard": heard,
                "skips": sum(e["kind"] == "lookup_skipped" for e in events),
                "lookups": len(scores["lookups_s"]),
                "field_correct": scores.get("field_correct"),
                "spoke_value": scores["spoke_value"],
                "joint": scores["joint"],
                "digital_silence": not np.any(playout[a * FRAME : b * FRAME]),
            }
        )
    write_json(
        ROOT / f"results/recorded-fields-action-browser-{arm}.json",
        {
            "weights": checks,
            "turns": records,
            "playout": file_hash(trace_dir / "playout.wav"),
            "trace": file_hash(trace_dir / "trace.json"),
            **{
                k: browser[k]
                for k in (
                    "frames",
                    "missing_mic_samples",
                    "capture_contiguous",
                    "playout_misses",
                    "compute_over_80ms",
                )
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("always", "scripted", "telephone", "rehearsed"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "action-paced.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        asyncio.run(paced(a.run, a.arm, a.device))
