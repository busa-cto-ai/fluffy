"""Replay held-out telephone audio through SEARCH, READ and the owned voice under four editions."""

import argparse
import fcntl
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .binding_human import books
from .corpus import ROOT, WORK, write_json
from .field_binding_data import CONFIG
from .governing_clock_words import normalize_clock
from .hours_data import HUMAN
from .hours_review import controlled_slots, replay, score, score_signal
from .listener_review import read
from .reasoning_data import BASE
from .session import Receptionist
from .telephone_eval import FRESH, path_for
from .telephone_fit import ARMS
from .voice import read_pcm

READER = Path("runs/receptionist-field-binding-01/factored/reader.pt")


def joint(heard, events, gold):
    metric = score(normalize_clock(heard), events, gold)
    turns = [e for e in events if e["kind"] == "grounded"]
    event = turns[0] if len(turns) == 1 else {}
    spans = (
        metric["one_turn"]
        and metric["source_version"]
        and event.get("field_evidence") == gold["spans"]
    )
    return {
        "one_turn": metric["one_turn"],
        "both_requested": event.get("field") == "hours",
        "source_version": metric["source_version"],
        "exact_spans": spans,
        "audible": metric["audible"],
        "exact_sentence": metric["exact_sentence"],
        "joint": spans and metric["audible"],
    }


def run_calls(run, arm, panels, mode, device):
    engine = Receptionist(
        path_for(run, arm),
        BASE / "retrieval.pt",
        READER,
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    if mode == "scoped":
        native = engine.slots
        engine.slots = lambda seq: controlled_slots(native, "learned-scoped", seq)
    transcribe = load_transcriber(WORK.parent / "whisper-small.en", device)
    transcripts = {}
    for panel in panels:
        manifest, offset = (
            (HUMAN, 0) if panel == "human" else (FRESH, len(read(HUMAN)["rows"]))
        )
        dest = run / "spoken" / arm / mode / panel
        asr_dir = dest / "asr-input"
        asr_dir.mkdir(parents=True, exist_ok=True)
        prov = {
            "weights": engine.checkpoints,
            "scope": mode,
            "grace": 2,
            "inputs": file_hash(manifest),
            "design": file_hash(CONFIG),
            "scripts": {
                k: file_hash(Path(__file__).with_name(k + ".py"))
                for k in (
                    "telephone_replay",
                    "binding_human",
                    "session",
                    "hours_review",
                    "field_binding_data",
                )
            },
        }
        marker = dest / "provenance.json"
        if marker.exists() and read(marker) != prov:
            raise ValueError("Spoken replay inputs changed")
        write_json(marker, prov)
        totals, edits = defaultdict(Counter), defaultdict(Counter)
        for i, row in enumerate(read(manifest)["rows"], offset):
            path = WORK / "human-fields/clips" / (row["id"] + ".wav")
            if file_hash(path) != row["wav_sha256"] or row["language"] != "en":
                raise ValueError("Wrong telephone input")
            record = dest / (row["id"] + ".json")
            cached = record.exists()
            trials = read(record) if cached else []
            if cached and len(trials) != 4:
                raise ValueError("Incomplete record")
            passes = []
            for j, (edit, pack, gold) in enumerate(books(i)):
                wav = dest / (row["id"] + "-" + edit + ".wav")
                body = (
                    pack.docs[gold["source"]]["sections"]["entry"]
                    if gold["source"]
                    else ""
                )
                info = {
                    "input": row["wav_sha256"],
                    "gold": gold,
                    "edit": edit,
                    "body": hashlib.sha256(body.encode()).hexdigest(),
                    "wav": wav.name,
                }
                if not cached:
                    sound, events = replay(engine, pack, read_pcm(path), 2)
                    write_wav(wav, sound)
                    trials.append(
                        {
                            **info,
                            "events": events,
                            "sha256": file_hash(wav),
                            "heard": score_signal(
                                sound, transcribe, transcripts, asr_dir
                            ),
                        }
                    )
                trial = trials[j]
                if (
                    any(trial[k] != v for k, v in info.items())
                    or file_hash(wav) != trial["sha256"]
                ):
                    raise ValueError("Changed trial or recording")
                outcome = joint(trial["heard"], trial["events"], gold)
                edits[edit].update(calls=1, **outcome)
                passes.append(outcome["joint"])
            if not cached:
                partial = record.with_suffix(".partial")
                write_json(partial, trials)
                partial.replace(record)
            for group in ["all", "primary"] if row.get("primary", True) else ["all"]:
                totals[group].update(requests=1, all_four=all(passes))
        write_json(
            ROOT / f"results/telephone-spoken-{arm}-{panel}-{mode}.json",
            {"provenance": prov, "editions": dict(edits), "sequences": dict(totals)},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("original", *ARMS))
    p.add_argument("panels", nargs="+", choices=("human", "introduced"))
    p.add_argument("--mode", choices=("scoped", "native"), default="scoped")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / f"spoken-{a.arm}-{a.mode}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_calls(a.run, a.arm, a.panels, a.mode, a.device)
