"""Replay the same human requests with equivalent weekday rows in the scoped handbook."""

import argparse
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .corpus import ROOT, WORK, write_json
from .hours_data import HUMAN
from .hours_fit import DESIGN
from .hours_layout import per_day, weekday_spans
from .hours_review import controlled_slots, handbooks, replay, score, score_signal
from .listener_review import read
from .reasoning_data import BASE
from .session import Receptionist
from .voice import read_pcm


def evaluate(run, device):
    listener = run / "listener.pt"
    if (
        file_hash(listener)
        != read(ROOT / "results/human-hours-training.json")["listener"]
    ):
        raise ValueError("Unexpected hours listener checkpoint")
    cfg = read(DESIGN)
    engine = Receptionist(
        listener,
        BASE / "retrieval.pt",
        BASE / "reader.pt",
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    native = engine.slots
    engine.slots = lambda seq: controlled_slots(native, "learned-scoped", seq)
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    folder = run / "spoken-explicit"
    folder.mkdir(exist_ok=True)
    scored = folder / "asr-input"
    scored.mkdir(exist_ok=True)
    cache = {}
    records = []
    books = [
        (cond, per_day(book, gold), gold)
        for cond, book, gold in handbooks()
        if cond != "empty"
    ]
    for caller in read(HUMAN)["rows"]:
        path = WORK / "human-fields/clips" / (caller["id"] + ".wav")
        if file_hash(path) != caller["wav_sha256"]:
            raise ValueError("Changed caller input")
        pcm = read_pcm(path)
        for cond, book, gold in books:
            sound, events = replay(engine, book, pcm, cfg["endpoint_grace_ticks"])
            heard = score_signal(sound, asr, cache, scored)
            trace = next((e for e in reversed(events) if e["kind"] == "grounded"), {})
            ref = weekday_spans(book, gold, trace["day"]) if trace else gold
            wav = folder / (caller["id"] + "-" + cond + ".wav")
            write_wav(wav, sound)
            records.append(
                {
                    "id": caller["id"],
                    "input_sha256": caller["wav_sha256"],
                    "condition": cond,
                    "gold": ref,
                    "events": events,
                    "wav": wav.name,
                    "sha256": file_hash(wav),
                    "transcript": heard,
                    "scores": score(heard, events, ref),
                }
            )
    totals = {}
    for cond, _, _ in books:
        scores = [r["scores"] for r in records if r["condition"] == cond]
        totals[cond] = {
            "total": len(scores),
            **{
                k: sum(s[k] for s in scores)
                for k in (
                    "source_version",
                    "two_spans",
                    "exact_sentence",
                    "audible",
                    "abstained",
                )
            },
        }
    correct = [
        {
            r["id"]
            for r in records
            if r["condition"] == cond
            and r["scores"]["two_spans"]
            and r["scores"]["audible"]
        }
        for cond in ("original", "revised")
    ]
    examples = sorted(set.intersection(*correct))
    write_json(folder / "traces.json", records)
    write_json(
        ROOT / "results/human-hours-transfer.json",
        {
            "stage": "Exploratory scoped human replay after the primary default-only result. Same trained weights and caller audio. Empty directory unchanged and scored in the primary replay.",
            "weights": engine.checkpoints,
            "trials": len(records),
            "scores": totals,
            "both_editions_spans_and_spoken": len(examples),
            "example": [r for r in records if examples and r["id"] == examples[0]],
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    evaluate(args.run, args.device)
