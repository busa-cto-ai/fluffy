"""Trace six previously unpronounceable closing times from edited READ spans to audio."""

import argparse
import fcntl
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .corpus import ROOT, WORK, write_json
from .governing_audio import replacement
from .hours_review import controlled_slots, replay
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN, READER, editions, inputs, outcome
from .schedule_voice_data import script
from .session import Receptionist
from .telephone_eval import path_for
from .voice import read_pcm


def edited_minutes():
    cases = list(editions(12000, 0))
    _, pack, gold = cases[0]
    old = gold["spans"]["closing"]
    a, b = old["span"]
    opening = gold["spans"]["opening"]["value"]
    body = pack.docs[gold["source"]]["sections"]["entry"]
    if body[a:b] != old["value"]:
        raise ValueError("Closing span differs")
    for minute in (13, 14, 16, 17, 18, 19):
        value = f"18:{minute}"
        spans = gold["spans"] | {"closing": {"span": [a, b], "value": value}}
        ref = gold | {
            "spans": spans,
            "text": script((opening, value)),
            "version": 100 + minute,
        }
        yield (
            value,
            replacement(pack, ref, body[:a] + value + body[b:], ref["version"]),
            ref,
        )
    yield cases[-1]


def run_audio(run, device):
    row, path = next(
        (r, p) for r, p in inputs("telephone") if r["id"] == "0ade4b6adcf941f0"
    )
    if file_hash(path) != row["wav_sha256"]:
        raise ValueError("Wrong evaluation caller")
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    report = {}
    for arm in ("parent", "separate", "together"):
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
        native = engine.slots
        engine.slots = lambda seq, fn=native: controlled_slots(
            fn, "learned-scoped", seq
        )
        engine.whole_schedule_voice = arm == "together"
        dest = run / "read-minutes" / arm
        dest.mkdir(parents=True, exist_ok=True)
        trials = []
        for i, (value, pack, gold) in enumerate(edited_minutes()):
            pcm, events = replay(engine, pack, read_pcm(path), 2)
            wav = dest / f"{i}.wav"
            write_wav(wav, pcm)
            heard = asr(wav)
            m = outcome("hours", gold, heard, events, row["question_end_s"])
            trials.append(
                {
                    "closing": value,
                    "source": gold["source"],
                    "version": gold["version"],
                    "heard": heard,
                    "wav_sha256": file_hash(wav),
                    "metrics": m,
                    "events": events,
                }
            )
        report[arm] = {
            "weights": engine.checkpoints,
            "caller": row["wav_sha256"],
            "trials": trials,
        }
        del engine
    write_json(ROOT / "results/schedule-voice-read-minutes.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "read-minutes.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_audio(a.run, a.device)
