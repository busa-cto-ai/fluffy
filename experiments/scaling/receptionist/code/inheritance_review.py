"""Run the wording comparison on audio and test retention on human and paced callers."""

import argparse
import asyncio
import fcntl
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .corpus import ROOT, WORK, write_json
from .default_rule_audio import HOURS, fresh_books
from .field_review import browser_trial
from .governing_clock_words import normalize_clock
from .hours_data import HUMAN
from .hours_review import controlled_slots, replay, score, score_signal
from .inheritance_audio import evaluate
from .listener_review import read
from .reasoning_data import BASE
from .session import Receptionist
from .voice import read_pcm
from .weekday_duplex import audit, replay_browser, trial_name


def human(run, arm, reader, device):
    folder = run / "human" / arm
    folder.mkdir(exist_ok=True, parents=True)
    engine = Receptionist(
        HOURS / "listener.pt",
        BASE / "retrieval.pt",
        reader,
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    native = engine.slots
    engine.slots = lambda seq: controlled_slots(native, "learned-scoped", seq)
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    scans = folder / "asr-input"
    scans.mkdir(exist_ok=True)
    cache = {}
    marker = folder / "provenance.json"
    provenance = {
        "weights": engine.checkpoints,
        "human": file_hash(HUMAN),
        "script": file_hash(Path(__file__)),
        "handbooks": file_hash(ROOT / "code/default_rule_audio.py"),
        "reader_code": file_hash(ROOT / "code/inheritance_reader.py"),
    }
    if marker.exists() and read(marker) != provenance:
        raise ValueError("Human replay inputs changed")
    write_json(marker, provenance)
    totals = {
        "callers": 0,
        "both_editions": 0,
        "both_editions_clock_normalized": 0,
        "empty_abstention": 0,
        "deleted_abstention": 0,
        "recognized_both": 0,
    }
    for i, row in enumerate(read(HUMAN)["rows"]):
        path = WORK / "human-fields/clips" / (row["id"] + ".wav")
        dest = folder / (row["id"] + ".json")
        digest = file_hash(path)
        if row["language"] != "en" or digest != row["wav_sha256"]:
            raise ValueError("Changed caller input")
        books = list(fresh_books(i))
        if not dest.exists():
            trials = []
            for edit, book, gold in books:
                sound, events = replay(engine, book, read_pcm(path), 2)
                heard = score_signal(sound, asr, cache, scans)
                wav = folder / (row["id"] + "-" + edit + ".wav")
                write_wav(wav, sound)
                t = next((e for e in reversed(events) if e["kind"] == "grounded"), {})
                trials.append(
                    {
                        "edit": edit,
                        "gold": gold,
                        "input": digest,
                        "trace": t,
                        "heard": heard,
                        "wav": wav.name,
                        "sha256": file_hash(wav),
                    }
                )
            tmp = dest.with_suffix(".partial")
            write_json(tmp, trials)
            tmp.replace(dest)
        flags = {}
        normalized = {}
        for r, (edit, _, gold) in zip(read(dest), books, strict=True):
            if (
                r["input"] != digest
                or r["edit"] != edit
                or r["gold"] != gold
                or file_hash(folder / r["wav"]) != r["sha256"]
            ):
                raise ValueError("Unmatched output or target")
            events = [r["trace"]] if r["trace"] else []
            s = score(r["heard"], events, gold)
            if edit == "original":
                totals["recognized_both"] += r["trace"].get("field") == "hours"
            if edit in ("deleted", "empty"):
                totals[edit + "_abstention"] += s["abstained"]
            flags[edit] = s["two_spans"] and s["audible"]
            normalized[edit] = (
                s["two_spans"]
                and score(normalize_clock(r["heard"]), events, gold)["audible"]
            )
        totals["callers"] += 1
        totals["both_editions"] += flags["original"] and flags["revised"]
        totals["both_editions_clock_normalized"] += (
            normalized["original"] and normalized["revised"]
        )
    write_json(
        ROOT / f"results/inheritance-human-{arm}.json",
        {"scores": totals, "provenance": provenance},
    )


async def paced(run, reader, device):
    options = {
        "output_root": run / "browser",
        "reader": reader,
        "endpoint_grace_ticks": 2,
    }
    if not (options["output_root"] / trial_name("parent", 2, None) / "duplex").exists():
        await replay_browser(
            run, "parent", device, prepare_trial=browser_trial, **options
        )
    audit(run, "parent", study="inheritance-wording", **options)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument(
        "task", choices=("wording-audio", "learned-human", "wording-human", "paced")
    )
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / (a.task + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        folder = a.run / "wording"
        if a.task == "wording-audio":
            evaluate(folder, "wording", a.device)
        elif a.task == "paced":
            asyncio.run(paced(a.run, folder / "reader.pt", a.device))
        else:
            arm = a.task.split("-")[0]
            reader = (folder if arm == "wording" else a.run) / "reader.pt"
            human(a.run, arm, reader, a.device)
