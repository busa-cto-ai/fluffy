"""Change only the spoken weekday while an office room answer is playing in Chromium."""

import argparse
import asyncio
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from aiohttp import web

from experiments.phase_b.b1_speech.code.build import write_wav
from src.admission import file_hash
from src.codec import FRAME, RATE

from .corpus import DAYS, FIELDS, ROOT, WORK, write_json
from .duplex_probe import score
from .listener_review import read
from .reasoning_data import BASE
from .retrieval import catalogue
from .serve import app
from .session import Receptionist
from .turn_features import trimmed
from .voice_text import reply
from .weekday_replay import ARMS, weights
from .weekday_speakers import DESIGN, SPLITS


def prepare(folder, voice):
    root = WORK / "callers" / SPLITS["fresh"]
    rows = read(root / "manifest.json")
    gold = catalogue("development", 0, 1)[1][0]
    rows = [
        next(
            r
            for r in rows
            if (r["speaker"], r["site"], r["field"], r["day"]) == (voice, 0, 2, d)
        )
        for d in (0, 4)
    ]
    write_trial(folder, root, rows, gold, "weekday-correction")


def write_trial(folder, root, rows, gold, name):
    for r in rows:
        if file_hash(root / r["wav"]) != r["sha256"]:
            raise ValueError("Unmatched correction recording")
    clips = [trimmed(root / r["wav"]) for r in rows]
    first = RATE // 2
    second = first + len(clips[0]) + round(RATE * 1.45)
    signal = np.zeros(second + len(clips[1]) + 6 * RATE, dtype="<i2")
    ranges = []
    for a, clip in zip((first, second), clips, strict=True):
        signal[a : a + len(clip)] = clip
        ranges.append([a, a + len(clip)])
    write_wav(folder / (name + ".wav"), signal)
    write_json(
        folder / "panel.json",
        [
            {
                "name": name,
                "profile": "current",
                "frames": (len(signal) + FRAME - 1) // FRAME,
                "question_ranges": ranges,
                "expected": [
                    reply(r["field"], gold[1][r["day"], r["field"]]["value"])
                    for r in rows
                ],
                "source": gold[0],
                "weekday": [DAYS[r["day"]] for r in rows],
                "field": [FIELDS[r["field"]] for r in rows],
                "capture_hashes": [
                    hashlib.sha256(c.tobytes()).hexdigest() for c in clips
                ],
                "input_hashes": [r["sha256"] for r in rows],
            }
        ],
    )


def trial_name(arm, grace, completion):
    if completion is not None:
        return f"{arm}-completion-{completion.parent.name}"
    return f"{arm}-grace{grace}" if grace else arm


async def replay_browser(
    run,
    arm,
    device,
    *,
    endpoint_grace_ticks=0,
    completion=None,
    prepare_trial=prepare,
    output_root=None,
    reader=None,
    voice_weights=None,
    make_service=app,
    speakers=None,
):
    if speakers is None:
        speakers = read(DESIGN)["fresh"]
    engine = Receptionist(
        weights(run, arm),
        BASE / "retrieval.pt",
        reader or BASE / "reader.pt",
        voice_weights or BASE / "voice.pt",
        device=device,
        reader_query="top1",
        assets=BASE,
        completion=completion,
    )
    base = (output_root or run) / trial_name(arm, endpoint_grace_ticks, completion)
    base.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=base) as tmp:
        staged = Path(tmp) / "duplex"
        staged.mkdir()
        traces = staged / "traces"
        traces.mkdir()
        runner = web.AppRunner(
            make_service(engine, traces, endpoint_grace_ticks=endpoint_grace_ticks),
            access_log=None,
        )
        await runner.setup()
        try:
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = str(runner.addresses[0][1])
            for voice in speakers:
                folder = staged / voice
                folder.mkdir()
                prepare_trial(folder, voice)
                with (folder / "browser.log").open("w") as log:
                    proc = await asyncio.create_subprocess_exec(
                        "node",
                        "experiments/phase_b/b4_retrieval/code/browser.cjs",
                        str(folder),
                        port,
                        stdout=log,
                        stderr=asyncio.subprocess.STDOUT,
                    )
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=100)
                    finally:
                        if proc.returncode is None:
                            proc.kill()
                            await proc.wait()
                    if proc.returncode:
                        raise RuntimeError((folder / "browser.log").read_text()[-1500:])
        finally:
            await runner.cleanup()
        for voice in speakers:
            score(staged / voice, traces, device)
        staged.rename(base / "duplex")


def audit(
    run,
    arm,
    *,
    endpoint_grace_ticks=0,
    study="weekday-speakers",
    completion=None,
    output_root=None,
    reader=None,
):
    from .carrier_errors import value_words

    name = trial_name(arm, endpoint_grace_ticks, completion)
    root = (output_root or run) / name / "duplex"
    cases = {}
    for voice in read(DESIGN)["fresh"]:
        folder = root / voice
        (trial,) = read(folder / "panel.json")
        result = read(folder / "score.json")
        browser = result["browser"]
        expected = {
            k: file_hash(weights(run, arm) if k == "listener" else BASE / (k + ".pt"))
            for k in ("listener", "reader", "retrieval", "voice")
        }
        if reader is not None:
            expected["reader"] = file_hash(reader)
        if completion:
            expected["completion"] = file_hash(completion)
        if browser["grounding_checkpoints"] != expected:
            raise ValueError("Wrong components on the browser clock")
        if browser["captured_question_sha256"] != trial["capture_hashes"]:
            raise ValueError("Browser captured a different caller signal")
        path = root / "traces" / browser["session"] / "trace.json"
        trace = read(path)["events"]
        lookups = [e for e in trace if e["kind"] == "lookup"]
        if completion:
            decisions = {
                e["tick"]: e["commit"] for e in trace if e["kind"] == "turn_completion"
            }
            valid = all(
                e["endpoint_grace_ticks"] in (0, 2)
                and decisions.get(e["tick"] - e["endpoint_grace_ticks"])
                is (e["endpoint_grace_ticks"] == 0)
                for e in lookups
            )
        else:
            valid = all(
                e.get("endpoint_grace_ticks", 0) == endpoint_grace_ticks
                for e in lookups
            )
        if not lookups or not valid:
            raise ValueError("Browser ran with a different turn endpoint")
        events = [e for e in trace if e["kind"] == "grounded"]
        corrections = browser["corrections"]
        cases[voice] = {
            "source_and_edition": len(events) == 2
            and all(
                e["source"] == trial["source"] and e["version"] == 1 for e in events
            ),
            "days": [e.get("day") for e in events],
            **(
                {
                    "fields": [e.get("field") for e in events],
                    "requested_fields": trial["field"],
                }
                if "field" in trial
                else {}
            ),
            "expected": trial["expected"],
            "played": result["played"],
            "correct_plans": [e["label"] for e in events] == trial["expected"],
            "correct_replacement_value": len(result["played"]) == 2
            and value_words(result["played"][-1]["heard"])
            == value_words(trial["expected"][-1]),
            "correct_replacement_transcript": result["correct_complete_replacement"],
            "corrections": corrections,
            **(
                {"lookup_grace_ticks": [e["endpoint_grace_ticks"] for e in lookups]}
                if completion
                else {}
            ),
            "capture_contiguous": browser["capture_contiguous"],
            "missing_mic_samples": browser["missing_mic_samples"],
            "playout_misses": browser["playout_misses"],
            "compute_over_80ms": browser["compute_over_80ms"],
            "frames": browser["frames"],
            "input": trial["input_hashes"],
            "trace": file_hash(path),
            "playout": file_hash(path.parent / "playout.wav"),
        }
    write_json(
        ROOT / f"results/{study}-browser-{name}.json",
        {
            "listener": file_hash(weights(run, arm)),
            **({"reader": file_hash(reader)} if reader is not None else {}),
            "endpoint_grace_ticks": endpoint_grace_ticks,
            **({"completion": file_hash(completion)} if completion else {}),
            "cases": cases,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--completion", type=Path)
    a = p.parse_args()
    if not (a.run / trial_name(a.arm, 0, a.completion) / "duplex").exists():
        asyncio.run(replay_browser(a.run, a.arm, a.device, completion=a.completion))
    audit(
        a.run,
        a.arm,
        completion=a.completion,
        study="turn-completion" if a.completion else "weekday-speakers",
    )
