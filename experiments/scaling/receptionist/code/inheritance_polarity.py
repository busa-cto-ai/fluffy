"""Reverse the instruction's verb and quantifier together while preserving its meaning."""

import argparse
import fcntl
import hashlib
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .carrier_errors import value_words
from .corpus import ROOT, WORK, write_json
from .field_pairs import SPLITS
from .governing_audio import replacement
from .governing_clock_words import normalize_clock
from .hours_review import replay, score_signal
from .inheritance_audio import library
from .listener_review import read
from .measure import abstains
from .reasoning_data import BASE
from .session import Receptionist
from .voice import read_pcm


def reverse_verb(edit, book, gold):
    doc = book.docs[gold["source"]]
    source = doc["sections"]["entry"]
    phrase, opposite = (
        ("Never consult", "Always disregard")
        if edit == "strict"
        else ("Always consult", "Never disregard")
    )
    if source.count(phrase) != 1:
        raise ValueError("Expected exactly one policy instruction")
    body = source.replace(phrase, opposite)
    val = gold["span"]["value"] if gold["span"] else None
    pos = body.index(val) if val else None
    target = {
        **gold,
        "version": gold["version"] + 100,
        "span": {"value": val, "span": [pos, pos + len(val)]} if val else None,
    }
    return replacement(book, target, body, target["version"]), target


def run_panel(run, device):
    trained = run / "wording"
    source = trained / "spoken/wording"
    dest = trained / "polarity"
    prior = read(source / "provenance.json")
    dest.mkdir(exist_ok=True)
    root = WORK / "callers" / SPLITS["paired"]
    reader = trained / "reader.pt"
    engine = Receptionist(
        BASE / "listener.pt",
        BASE / "retrieval.pt",
        reader,
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    if engine.checkpoints != prior["model"]:
        raise ValueError("Weights differ from the scored panel")
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    cache = {}
    scans = dest / "asr-input"
    scans.mkdir(exist_ok=True)
    stats = {
        "callers": 0,
        "both_consult": 0,
        "both_disregard": 0,
        "all_four": 0,
        "conditions": {},
    }
    for row in read(root / "manifest.json"):
        if row["site"] != 2:
            continue
        path = root / row["wav"]
        digest = file_hash(path)
        if digest != row["sha256"]:
            raise ValueError("Input mismatch")
        pcm = read_pcm(path)
        old = {r["edit"]: r for r in read(source / (row["id"] + ".json"))}
        records = []
        passed = {}
        for edit, book, gold in library(row):
            if edit not in ("strict", "inherit"):
                continue
            original = old[edit]
            r = original
            body = book.docs[gold["source"]]["sections"]["entry"]
            if (
                r["gold"] != gold
                or r["input"] != digest
                or r["body"] != hashlib.sha256(body.encode()).hexdigest()
                or file_hash(source / r["wav"]) != r["sha256"]
            ):
                raise ValueError("Original acoustic condition changed")
            for arm in ("consult", "disregard"):
                if arm == "disregard":
                    book, gold = reverse_verb(edit, book, gold)
                    sound, events = replay(engine, book, pcm, 2)
                    heard = score_signal(sound, asr, cache, scans)
                    wav = dest / (row["id"] + "-" + edit + ".wav")
                    write_wav(wav, sound)
                    trace = next(
                        (e for e in reversed(events) if e["kind"] == "grounded"), {}
                    )
                    body = book.docs[gold["source"]]["sections"]["entry"]
                    r = {
                        "input": digest,
                        "gold": gold,
                        "heard": heard,
                        "trace": trace,
                        "sha256": file_hash(wav),
                        "wav": wav.name,
                        "body": hashlib.sha256(body.encode()).hexdigest(),
                    }
                t = r["trace"]
                if any(
                    t.get(k) != original["trace"].get(k)
                    for k in ("day", "field", "site", "query", "source")
                ):
                    raise ValueError("Changed upstream choices")
                sound_ok = (
                    abstains(r["heard"])
                    if gold["span"] is None
                    else value_words(normalize_clock(r["heard"]))
                    == value_words(gold["answer"])
                )
                span = (
                    bool(t)
                    and all(t.get(k) == gold[k] for k in ("source", "version"))
                    and t.get("evidence") == gold["span"]
                )
                passed[arm, edit] = span and sound_ok
                label = f"{arm}-{edit}"
                stats["conditions"][label] = (
                    stats["conditions"].get(label, 0) + passed[arm, edit]
                )
                records.append({"condition": label, **r, "joint": passed[arm, edit]})
        stats["callers"] += 1
        for arm in ("consult", "disregard"):
            stats["both_" + arm] += passed[arm, "strict"] and passed[arm, "inherit"]
        stats["all_four"] += all(passed.values())
        write_json(dest / (row["id"] + ".json"), records)
    write_json(
        ROOT / "results/inheritance-polarity.json",
        {
            "weights": engine.checkpoints,
            "protocol": file_hash(Path(__file__)),
            "scores": stats,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "polarity.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_panel(a.run, a.device)
