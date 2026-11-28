"""Hold caller PCM and handbook facts fixed while crossing modifier and verb on air."""

import argparse
import fcntl
import hashlib
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .admission import verify_rows
from .carrier_errors import value_words
from .corpus import ROOT, WORK, write_json
from .field_pairs import SPLITS
from .governing_audio import replacement
from .governing_clock_words import normalize_clock
from .hours_review import replay, score_signal
from .inheritance_audio import library
from .listener_review import read
from .measure import abstains
from .operator_data import DESIGN
from .operator_fit import PARENT
from .reasoning_data import BASE
from .session import Receptionist
from .voice import read_pcm


def cases(row, cfg):
    books = {e: (b, g) for e, b, g in library(row)}
    idx = 4 * row["day"] + 2 * row["field"] + int(row["speaker"] == "am_eric")
    fresh = cfg["fresh_verbs"][idx % len(cfg["fresh_verbs"])]
    mods = cfg["fresh_modifiers"][(idx // 3) % len(cfg["fresh_modifiers"])]
    for panel, verbs, prefix, num in (
        ("original", ("consult", "disregard"), ("Always", "Never"), 10),
        ("reserved", fresh, mods, 20),
    ):
        for op, verb in enumerate(verbs):
            for neg, modifier in enumerate(prefix):
                edit = "inherit" if op == neg else "strict"
                book, gold = books[edit]
                body = book.docs[gold["source"]]["sections"]["entry"]
                prior = ("Always" if edit == "inherit" else "Never") + " consult"
                if body.count(prior) != 1:
                    raise ValueError("Ambiguous source instruction")
                body = body.replace(prior, modifier + " " + verb)
                version = num + 2 * op + neg
                expected = dict(gold, version=version)
                if gold["span"]:
                    value = gold["span"]["value"]
                    a = body.index(value)
                    expected["span"] = {"value": value, "span": [a, a + len(value)]}
                yield (
                    f"{panel}-{op}{neg}",
                    replacement(book, expected, body, version),
                    expected,
                )
    for edit in ("revised", "unsupported", "explicit", "empty"):
        yield edit, *books[edit]


def evaluate(run, arm, device):
    reader = PARENT if arm == "parent" else run / arm / "reader.pt"
    cfg = read(DESIGN)
    folder = run / "spoken" / arm
    folder.mkdir(exist_ok=True, parents=True)
    engine = Receptionist(
        BASE / "listener.pt",
        BASE / "retrieval.pt",
        reader,
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    transcribe = load_transcriber(WORK.parent / "whisper-small.en", device)
    cache = {}
    scans = folder / "asr-input"
    scans.mkdir(exist_ok=True)
    root = WORK / "callers" / SPLITS["paired"]
    rows = read(root / "manifest.json")
    verify_rows(SPLITS["paired"], "input", rows)
    signature = {
        "weights": engine.checkpoints,
        "design": file_hash(DESIGN),
        "script": file_hash(Path(__file__)),
        "module": file_hash(ROOT / "code/operator_reader.py"),
        "library": file_hash(ROOT / "code/inheritance_audio.py"),
    }
    marker = folder / "provenance.json"
    if marker.exists() and read(marker) != signature:
        raise ValueError("Changed trial provenance")
    write_json(marker, signature)
    scores = {}
    complete = {"original": 0, "reserved": 0, "all_controls": 0}
    example = {}
    for row in rows:
        if row["site"] != 2:
            continue
        path = root / row["wav"]
        digest = file_hash(path)
        if row["language"] != "en" or digest != row["sha256"]:
            raise ValueError("Wrong caller recording")
        pcm = read_pcm(path)
        manifest = folder / (row["id"] + ".json")
        panel = list(cases(row, cfg))
        if not manifest.exists():
            records = []
            for tag, book, gold in panel:
                sound, events = replay(engine, book, pcm, 2)
                heard = score_signal(sound, transcribe, cache, scans)
                t = next((e for e in reversed(events) if e["kind"] == "grounded"), {})
                wav = folder / (row["id"] + "-" + tag + ".wav")
                write_wav(wav, sound)
                body = (
                    book.docs[gold["source"]]["sections"]["entry"]
                    if gold["source"]
                    else ""
                )
                records.append(
                    {
                        "tag": tag,
                        "input": digest,
                        "body": hashlib.sha256(body.encode()).hexdigest(),
                        "gold": gold,
                        "trace": t,
                        "heard": heard,
                        "wav": wav.name,
                        "sha256": file_hash(wav),
                    }
                )
            tmp = manifest.with_suffix(".partial")
            write_json(tmp, records)
            tmp.replace(manifest)
        success = {}
        source_binding = None
        for item, (tag, book, gold) in zip(read(manifest), panel, strict=True):
            body = (
                book.docs[gold["source"]]["sections"]["entry"] if gold["source"] else ""
            )
            if (
                item["tag"] != tag
                or item["gold"] != gold
                or item["input"] != digest
                or item["body"] != hashlib.sha256(body.encode()).hexdigest()
                or file_hash(folder / item["wav"]) != item["sha256"]
            ):
                raise ValueError("Changed trial assets")
            t = item["trace"]
            bound = bool(t) and all(t.get(k) == gold[k] for k in ("source", "version"))
            slots = tuple(t.get(k) for k in ("query", "site", "field", "day"))
            if source_binding is not None and slots != source_binding:
                raise ValueError("Handbook changed acoustic slots")
            source_binding = slots
            good_span = bound and t.get("evidence") == gold["span"]
            audible = (
                value_words(normalize_clock(item["heard"]))
                == value_words(gold["answer"])
                if gold["span"]
                else abstains(item["heard"])
            )
            success[tag] = good_span and audible
            count = scores.setdefault(
                tag, {"calls": 0, "source": 0, "span": 0, "audible": 0, "joint": 0}
            )
            for k, v in (
                ("calls", 1),
                ("source", bound),
                ("span", good_span),
                ("audible", audible),
                ("joint", success[tag]),
            ):
                count[k] += v
        for name in ("original", "reserved"):
            passed = all(success[name + "-" + c] for c in ("00", "01", "10", "11"))
            complete[name] += passed
            if passed:
                example.setdefault(name, row["id"])
        complete["all_controls"] += all(
            success[k] for k in ("revised", "unsupported", "explicit", "empty")
        )
    write_json(
        ROOT / f"results/operator-spoken-{arm}.json",
        {
            "provenance": signature,
            "scores": scores,
            "complete": complete,
            "example": example,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("parent", "direct", "factored"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / (a.arm + "-audio.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        evaluate(a.run, a.arm, a.device)
