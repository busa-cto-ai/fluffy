"""Trace per-field revisions through speech, including room numbers."""

import argparse
import fcntl
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .admission import verify_rows
from .carrier_errors import value_words
from .corpus import ROOT, WORK, write_json
from .field_authority import DESIGN, editions
from .governing_audio import replacement
from .governing_clock_words import normalize_clock
from .hours_review import replay, score_signal
from .listener_review import read
from .measure import abstains
from .reasoning_data import BASE
from .retrieval import catalogue
from .scope_evaluation import checkpoint
from .session import Receptionist
from .voice import read_pcm
from .voice_text import reply


def evaluate(run, arm, device):
    dest = run / "field-speech" / arm
    scans = dest / "asr-input"
    scans.mkdir(parents=True, exist_ok=True)
    split = "development-weekday"
    root = WORK / "callers" / split
    rows = read(root / "manifest.json")
    verify_rows(split, "input", rows)
    library = [r for r in rows if r["site"] == 2]
    if (
        len({(r["day"], r["field"], r["speaker"]) for r in library}) != len(library)
        or len(library) != 30
    ):
        raise ValueError("Expected 30 different weekday/field/voice recordings")
    engine = Receptionist(
        BASE / "listener.pt",
        BASE / "retrieval.pt",
        checkpoint(run, arm),
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    prov = {
        "weights": engine.checkpoints,
        "files": {
            p.name: file_hash(p)
            for p in (
                DESIGN,
                Path(__file__),
                ROOT / "code/field_authority.py",
                root / "manifest.json",
            )
        },
    }
    marker = dest / "provenance.json"
    if marker.exists() and read(marker) != prov:
        raise ValueError("Changed field replay")
    write_json(marker, prov)
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    cache, edits, overall = {}, defaultdict(Counter), Counter()
    for row in library:
        field = row["field"]
        idx = 81000 + row["day"] + 5 * field + 15 * int(row["speaker"] == "am_eric")
        book, refs = catalogue("development", idx, 1)
        src = refs[2][0]
        pcm = read_pcm(root / row["wav"])
        manifest = dest / (row["id"] + ".json")
        rows_out = read(manifest) if manifest.exists() else []
        if rows_out and len(rows_out) != 4:
            raise ValueError("Incomplete field panel")
        passed = []
        for j, r in enumerate(editions("confirmation", idx, read(DESIGN))):
            span = r["spans"][field]
            gold = {
                "source": src,
                "version": j + 1,
                "span": span,
                "answer": reply(field, span["value"] if span else None),
            }
            identity = {
                "input": row["sha256"],
                "body": hashlib.sha256(r["body"].encode()).hexdigest(),
                "edit": r["edit"],
                "gold": gold,
            }
            wav = dest / (row["id"] + "-" + r["edit"] + ".wav")
            if j == len(rows_out):
                pack = replacement(book, gold, r["body"], j + 1)
                sound, events = replay(engine, pack, pcm, 2)
                heard = score_signal(sound, asr, cache, scans)
                write_wav(wav, sound)
                trace = next(
                    (e for e in reversed(events) if e["kind"] == "grounded"), {}
                )
                rows_out.append(
                    {
                        **identity,
                        "trace": trace,
                        "heard": heard,
                        "wav": wav.name,
                        "sha256": file_hash(wav),
                    }
                )
            item = rows_out[j]
            if (
                any(item[k] != v for k, v in identity.items())
                or file_hash(wav) != item["sha256"]
            ):
                raise ValueError("Mismatched field replay")
            trace = item["trace"]
            bound = trace.get("source") == src and trace.get("version") == j + 1
            exact = bound and trace.get("evidence") == span
            audible = (
                value_words(normalize_clock(item["heard"]))
                == value_words(gold["answer"])
                if span
                else abstains(item["heard"])
            )
            passed.append(exact and audible)
            edits[r["edit"]].update(
                calls=1,
                bound=int(bound),
                exact=int(exact),
                audible=int(audible),
                joint=int(passed[-1]),
            )
        if not manifest.exists():
            partial = manifest.with_suffix(".partial")
            write_json(partial, rows_out)
            partial.replace(manifest)
        overall["recordings"] += 1
        overall["all_edits"] += all(passed)
        overall[("opening", "closing", "room")[field]] += all(passed)
    write_json(
        ROOT / f"results/field-authority-spoken-{arm}.json",
        {"provenance": prov, "conditions": dict(edits), "complete": dict(overall)},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("context", "support", "admission", "copy"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / ("field-speech-" + a.arm + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        evaluate(a.run, a.arm, a.device)
