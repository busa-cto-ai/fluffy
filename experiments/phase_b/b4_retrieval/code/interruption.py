"""Hold a real READ in flight while a second spoken question supersedes it."""

import argparse
import json
import threading
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from experiments.phase_b.b3_evidence.code.evaluate import sound, transcript_fact
from src.admission import file_hash
from src.codec import FRAME

from .evaluate import QUESTIONS, checks
from .session import Engine, Session


def run(out, *, model_dir=None):
    engine = Engine(model_dir=model_dir)
    out.mkdir(parents=True, exist_ok=False)
    session = Session(engine)
    entered, release = threading.Event(), threading.Event()
    events = []
    blocks = []
    original = session.tools.ledger.pack.read

    def delayed(row, *args):
        passage = original(row, *args)
        if row.source == "h17":
            entered.set()
            if not release.wait(20):
                raise TimeoutError("Held READ never released")
        return passage

    def step(frame):
        _, pcm, ev = session.step(frame)
        events.extend(ev)
        blocks.append(pcm)
        if any(e["kind"] == "superseded" for e in ev):
            release.set()
        tools = session.tools
        if tools.future is not None and not (
            tools.stage == "read" and not release.is_set()
        ):
            tools.future.result(timeout=10)

    quiet = np.zeros(FRAME, dtype="<i2")
    try:
        with patch.object(session.tools.ledger.pack, "read", side_effect=delayed):
            for frame in sound(QUESTIONS["hours"][0]):
                step(frame)
            for _ in range(8):
                step(quiet)
            assert entered.wait(5), "Office READ never reached the backend"
            held_tick = session.tick
            for _ in range(8):
                step(quiet)
            for frame in sound(QUESTIONS["badge"][0]):
                step(frame)
            for _ in range(45):
                step(quiet)
    finally:
        release.set()
        session.close()
    wav = out / "playback.wav"
    write_wav(wav, np.concatenate(blocks))
    transcript = load_transcriber(Path("work/whisper-small.en"), "cuda")(wav)
    onsets = [i for i, e in enumerate(events) if e["kind"] == "onset"]
    first, second = events[: onsets[1]], events[onsets[1] :]
    prior = [e for e in first if e["kind"] == "read"]
    obsolete = [e for e in second if e["kind"] == "superseded"]
    check = checks(
        second, "office badge", "d93", "east", transcript_fact(transcript), 1
    )
    check.update(
        held_read=len(prior) == len(obsolete) == 1
        and prior[0]["source"] == "h17"
        and prior[0]["request"] == obsolete[0]["request"],
        held_ticks=obsolete[0]["tick"] - held_tick >= 8,
        accepted_only_current=[e["source"] for e in events if e["kind"] == "accepted"]
        == ["d93"],
        silent_until_return=not np.any(
            np.concatenate(
                blocks[
                    : next(e["tick"] for e in second if e["kind"] == "evidence_ready")
                ]
            )
        ),
    )
    report = {
        "checks": check,
        "events": events,
        "transcript": transcript,
        "held_tick": held_tick,
        "waveform_sha256": file_hash(wav),
        "checkpoints": engine.checkpoints,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(check, transcript)
    return all(check.values())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--model-dir", type=Path, help="Verified B4 inference weights directory")
    a = p.parse_args()
    raise SystemExit(0 if run(a.out, model_dir=a.model_dir) else 1)
