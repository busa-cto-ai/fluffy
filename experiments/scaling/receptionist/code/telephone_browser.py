"""Repeat two preordered human caller recordings while replacing the handbook on a browser clock."""

import argparse
import asyncio
import fcntl
import hashlib
from pathlib import Path

import numpy as np

from experiments.phase_b.b1_speech.code.build import write_wav
from src.admission import file_hash
from src.codec import FRAME, RATE

from .binding_human import books
from .corpus import ROOT, WORK, write_json
from .hours_review import controlled_slots
from .listener_review import read
from .reasoning_data import BASE
from .serve import handbook_app
from .telephone_eval import FRESH, path_for
from .telephone_replay import READER, joint
from .voice import read_pcm
from .weekday_duplex import replay_browser, trial_name


async def run_browser(run, arm, device):
    selected = [r for r in read(FRESH)["rows"] if r["primary"]][:2]
    report = await replay_editions(
        run, arm, device, selected, list(books(36)), BASE / "voice.pt", run / "paced"
    )
    write_json(ROOT / f"results/telephone-browser-{arm}.json", report)


async def replay_editions(
    run, arm, device, selected, editions, voice, output, *, whole=False, reader=READER
):
    cases = {r["id"]: r for r in selected}
    packs = {name: pack for name, pack, _ in editions}

    def service(engine, traces, *, endpoint_grace_ticks):
        engine.whole_schedule_voice = whole
        native = engine.slots
        engine.slots = lambda seq: controlled_slots(native, "learned-scoped", seq)
        return handbook_app(
            engine,
            traces,
            packs,
            tuple(packs),
            "Ask for the branch hours after each schedule change.",
            endpoint_grace_ticks,
        )

    def prepare(dest, case):
        row = cases[case]
        path = WORK / "human-fields/clips" / (case + ".wav")
        if file_hash(path) != row["wav_sha256"]:
            raise ValueError("Wrong telephone caller")
        pcm = read_pcm(path)
        stride = ((len(pcm) + 7 * RATE + FRAME - 1) // FRAME) * FRAME
        starts = [6 * FRAME + j * stride for j in range(len(editions))]
        signal = np.zeros(starts[-1] + stride, dtype="<i2")
        for start in starts:
            signal[start : start + len(pcm)] = pcm
        write_wav(dest / "hours.wav", signal)
        write_json(
            dest / "panel.json",
            [
                {
                    "name": "hours",
                    "profile": editions[0][0],
                    "frames": len(signal) // FRAME,
                    "question_ranges": [[s, s + len(pcm)] for s in starts],
                    "question_sha256": hashlib.sha256(pcm.tobytes()).hexdigest(),
                    "handbook_changes": [
                        {"profile": edit, "capture_frame": s // FRAME - 6}
                        for s, (edit, _, _) in zip(
                            starts[1:], editions[1:], strict=True
                        )
                    ],
                    "sources": [g["source"] for _, _, g in editions],
                    "versions": [g["version"] for _, _, g in editions],
                    "expected": [g["text"] for _, _, g in editions],
                }
            ],
        )

    dest = output / trial_name(arm, 2, None) / "duplex"
    if not dest.exists():
        await replay_browser(
            run,
            arm,
            device,
            endpoint_grace_ticks=2,
            prepare_trial=prepare,
            output_root=output,
            reader=reader,
            voice_weights=voice,
            make_service=service,
            speakers=list(cases),
        )
    weights = {
        name: file_hash(path)
        for name, path in (
            ("listener", path_for(run, arm)),
            ("reader", reader),
            ("retrieval", BASE / "retrieval.pt"),
            ("voice", voice),
        )
    }
    results = {}
    for case, row in cases.items():
        score = read(dest / case / "score.json")
        browser = score["browser"]
        trace_dir = dest / "traces" / browser["session"]
        trace = trace_dir / "trace.json"
        events = read(trace)["events"]
        changes = [e for e in events if e["kind"] == "handbook"]
        (panel,) = read(dest / case / "panel.json")
        if (
            browser["grounding_checkpoints"] != weights
            or not score["identical_questions_captured"]
            or len(changes) != len(editions)
        ):
            raise ValueError("Invalid paced comparison")
        outcomes = {}
        for j, ((edit, _, gold), (a, b)) in enumerate(
            zip(editions, panel["question_ranges"], strict=True)
        ):
            start = a // FRAME
            end = changes[j + 1]["tick"] if j + 1 < len(changes) else browser["frames"]
            if (
                changes[j]["profile"] != edit
                or not changes[j]["tick"] <= start < b / FRAME <= end
            ):
                raise ValueError("Handbook changed during the question")
            ground = [
                e
                for e in events
                if e["kind"] == "grounded" and start <= e["tick"] < end
            ]
            if whole and any(
                e.get("schedule_rendering") != "whole"
                for e in ground
                if e.get("spoken_clauses")
            ):
                raise ValueError("Wrong schedule rendering mode on the speech trace")
            clips = [p for p in score["played"] if start <= p["first_tick"] < end]
            heard = " ".join(p["heard"] for p in clips)
            lookups = [
                (e["tick"] + 1 - start) * FRAME / RATE
                for e in events
                if e["kind"] == "lookup" and start <= e["tick"] < end
            ]
            question_end = (
                160 + row["start_ms"] + row["duration_ms"] - row["crop_ms"][0]
            ) / 1000
            outcome = joint(heard, ground, gold)
            outcomes[edit] = {
                **outcome,
                "lookup_seconds_from_input": lookups,
                "joint_after_annotated_end": outcome["joint"]
                and len(lookups) == 1
                and lookups[0] >= question_end,
                "heard": heard,
                "planned": [e["label"] for e in ground],
                "turns": len(ground),
            }
        results[case] = {
            "speaker": row["speaker"],
            "input": row["wav_sha256"],
            "same_capture": score["identical_questions_captured"],
            "editions": outcomes,
            "trace": file_hash(trace),
            "playout": file_hash(trace_dir / "playout.wav"),
            **{
                k: browser[k]
                for k in (
                    "frames",
                    "capture_contiguous",
                    "missing_mic_samples",
                    "playout_misses",
                    "compute_over_80ms",
                )
            },
        }
    return {"weights": weights, "scope": "office supplied", "cases": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("wording", "lexical"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "paced.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        asyncio.run(run_browser(a.run, a.arm, a.device))
