"""Replace the governing instruction and then the ordinary value on one browser clock."""

import argparse
import asyncio
import fcntl
import hashlib
from pathlib import Path

import numpy as np

from experiments.phase_b.b1_speech.code.build import write_wav
from src.admission import file_hash
from src.codec import FRAME, RATE

from .carrier_errors import value_words
from .corpus import ROOT, WORK, write_json
from .field_pairs import SPLITS
from .governing_clock_words import normalize_clock
from .inheritance_audio import evaluate, library
from .listener_review import read
from .measure import abstains
from .reasoning_data import BASE
from .serve import handbook_app
from .turn_features import trimmed
from .weekday_duplex import replay_browser, trial_name


def profiles():
    # One fixed Wednesday case selected from the first fit's offline successes.
    row = {"day": 2, "field": 0, "site": 2, "speaker": "af_aoede"}
    return {
        e: (b, g) for e, b, g in library(row) if e in ("strict", "inherit", "revised")
    }


def service(engine, traces, *, endpoint_grace_ticks):
    packs = {e: book for e, (book, _) in profiles().items()}
    return handbook_app(
        engine,
        traces,
        packs,
        ("Full replacement", "Inherit the ordinary time", "Updated ordinary time"),
        "Ask when the library opens on Wednesday. Repeat the question after each handbook change.",
        endpoint_grace_ticks,
    )


def trial(dest, voice, *, books=None):
    books = profiles() if books is None else books
    root = WORK / "callers" / SPLITS["paired"]
    row = next(
        r
        for r in read(root / "manifest.json")
        if (r["site"], r["day"], r["field"], r["speaker"]) == (2, 2, 0, voice)
    )
    path = root / row["wav"]
    if file_hash(path) != row["sha256"]:
        raise ValueError("Changed caller recording")
    pcm = trimmed(path)
    start = RATE // 2
    stride = len(pcm) + 6 * RATE
    spans = [
        (start + i * stride, start + i * stride + len(pcm)) for i in range(len(books))
    ]
    signal = np.zeros(spans[-1][1] + 6 * RATE, dtype="<i2")
    for a, b in spans:
        signal[a:b] = pcm
    name = "repeat-library-opening"
    write_wav(dest / (name + ".wav"), signal)
    write_json(
        dest / "panel.json",
        [
            {
                "name": name,
                "profile": next(iter(books)),
                "frames": (len(signal) + FRAME - 1) // FRAME,
                "question_ranges": spans,
                "question_sha256": hashlib.sha256(pcm.tobytes()).hexdigest(),
                "handbook_changes": [
                    {"capture_frame": s // FRAME - 6, "profile": p}
                    for (s, _), p in zip(spans[1:], list(books)[1:], strict=True)
                ],
                "expected": [g["answer"] for _, g in books.values()],
                "sources": [g["source"] for _, g in books.values()],
                "versions": [g["version"] for _, g in books.values()],
            }
        ],
    )


async def live(run, device):
    await revisions(
        run,
        device,
        run / "general/reader.pt",
        run / "general/browser",
        profiles,
        service,
        "inheritance-live-revisions",
    )


async def revisions(run, device, reader, root, make_books, make_service, study):
    folder = root / trial_name("parent", 2, None) / "duplex"
    books = make_books()
    if not folder.exists():
        await replay_browser(
            run,
            "parent",
            device,
            endpoint_grace_ticks=2,
            reader=reader,
            output_root=root,
            prepare_trial=lambda dest, voice: trial(dest, voice, books=books),
            make_service=make_service,
        )
    report = {}
    for voice in ("af_aoede", "am_eric"):
        path = folder / voice
        (panel,) = read(path / "panel.json")
        score = read(path / "score.json")
        browser = score["browser"]
        weights = {
            k: file_hash(reader if k == "reader" else BASE / (k + ".pt"))
            for k in ("reader", "listener", "voice", "retrieval")
        }
        if (
            weights != browser["grounding_checkpoints"]
            or not score["identical_questions_captured"]
            or not score["changes_applied_before_questions"]
        ):
            raise ValueError(
                "Component, captured question or handbook timeline mismatch"
            )
        trace_dir = folder / "traces" / browser["session"]
        ground = [
            e
            for e in read(trace_dir / "trace.json")["events"]
            if e["kind"] == "grounded"
        ]
        outputs = score["played"]
        expected = list(books.values())
        correct = []
        for r, e, (_, gold) in zip(outputs, ground, expected, strict=True):
            value = (
                abstains(r["heard"])
                if gold["span"] is None
                else value_words(normalize_clock(r["heard"]))
                == value_words(gold["answer"])
            )
            correct.append(
                value
                and e.get("evidence") == gold["span"]
                and all(e.get(k) == gold[k] for k in ("source", "version"))
            )
        report[voice] = {
            "correct": correct,
            "expected": panel["expected"],
            "heard": [r["heard"] for r in outputs],
            "source_versions": [r["version"] for r in outputs],
            "frames": browser["frames"],
            "capture_contiguous": browser["capture_contiguous"],
            "missing_mic_samples": browser["missing_mic_samples"],
            "playout_misses": browser["playout_misses"],
            "compute_over_80ms": browser["compute_over_80ms"],
            "playout": file_hash(trace_dir / "playout.wav"),
            "session": browser["session"],
            "trace": file_hash(trace_dir / "trace.json"),
        }
    write_json(
        ROOT / f"results/{study}.json",
        {"reader": file_hash(reader), "cases": report},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("task", choices=("replay", "browser"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / ("general-" + a.task + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if a.task == "browser":
            asyncio.run(live(a.run, a.device))
        else:
            evaluate(a.run / "general", "general", a.device)
