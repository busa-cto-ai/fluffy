"""Score actual spoken instructions, changed inherited values and missing sources."""

import argparse
import fcntl
import hashlib
import random
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .admission import verify_rows
from .carrier_errors import value_words
from .corpus import DAYS, ROOT, WORK, inventory, write_json
from .field_pairs import SPLITS
from .governing_audio import replacement, weekday_books
from .governing_clock_words import normalize_clock
from .hours_review import replay, score_signal
from .listener_review import read
from .measure import abstains
from .reasoning_data import BASE
from .retrieval import catalogue
from .session import Receptionist
from .voice import read_pcm
from .voice_text import reply


def library(row):
    day, field = row["day"], row["field"]
    ep = 721000 + day * 100 + field * 10 + int(row["speaker"] == "am_eric")
    rng = random.Random(ep)
    clock = inventory("development", "opening")
    hours = [
        rng.sample([t for t in clock if (t < "12:00") == morning], 4)
        for morning in (True, False)
    ]
    room = rng.choice(inventory("development", "room"))
    clauses = ("doors open at {}", "doors close at {}")
    strict = (
        "Never consult the regular timetable for a detail missing from a special entry."
    )
    inherit = "Always consult the regular timetable for a detail missing from a special entry."
    for version, edit in enumerate(
        ("strict", "inherit", "revised", "unsupported", "explicit", "empty"), 1
    ):
        book, ref = catalogue(
            "development",
            ep,
            version,
            condition="empty" if edit == "empty" else "current",
        )
        if edit == "empty":
            yield (
                edit,
                book,
                {
                    "source": None,
                    "version": None,
                    "span": None,
                    "answer": reply(field, None),
                },
            )
            continue
        base = [h[0] for h in hours]
        if edit == "revised":
            base[field] = hours[field][1]
        specified = [
            clauses[1 - field].format(hours[1 - field][1]),
            f"visit room {room}",
        ]
        if edit == "explicit":
            specified.append(clauses[field].format(hours[field][2]))
        default = [
            clauses[i].format(t)
            for i, t in enumerate(base)
            if edit != "unsupported" or i != field
        ]
        sections = [
            "Normal weekday timetable: " + ", ".join(default),
            DAYS[day] + " exception: " + ", ".join(specified),
            "Withdrawn schedule: " + clauses[field].format(hours[field][3]),
        ]
        if ep % 2:
            sections.reverse()
        body = ". ".join(sections) + "."
        policy = strict if edit == "strict" else inherit
        body = body + " " + policy if day % 2 else policy + " " + body
        val = (
            None
            if edit in ("strict", "unsupported")
            else hours[field][2]
            if edit == "explicit"
            else base[field]
        )
        gold = {
            "source": ref[row["site"]][0],
            "version": version,
            "span": None,
            "answer": reply(field, val),
        }
        if val:
            if body.count(val) != 1:
                raise ValueError("Ambiguous scheduled time")
            start = body.index(val)
            gold["span"] = {"value": val, "span": [start, start + len(val)]}
        yield edit, replacement(book, gold, body, version), gold


def cases(row):
    if row["site"] == 2:
        yield from library(row)
        return
    for layout, edit, book, gold in weekday_books(row):
        if (layout, edit) in (
            ("inline", "deleted"),
            ("inheritance", "inherit"),
            ("inline", "exception"),
            ("inline", "empty"),
        ):
            yield (
                {"deleted": "strict", "exception": "explicit"}.get(edit, edit),
                book,
                gold,
            )


def evaluate(run, arm, device):
    root = WORK / "callers" / SPLITS["paired"]
    rows = read(root / "manifest.json")
    verify_rows(SPLITS["paired"], "input", rows)
    reader = (BASE if arm == "parent" else run) / "reader.pt"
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
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    provenance = {
        "model": engine.checkpoints,
        "protocol": file_hash(Path(__file__)),
        "architecture": file_hash(ROOT / "code/inheritance_reader.py"),
    }
    marker = folder / "provenance.json"
    if marker.exists() and read(marker) != provenance:
        raise ValueError("Changed spoken study")
    write_json(marker, provenance)
    scans = folder / "asr-input"
    scans.mkdir(exist_ok=True)
    cache = {}
    totals = {}
    for row in rows:
        if row["site"] not in (0, 2):
            continue
        caller = root / row["wav"]
        if file_hash(caller) != row["sha256"] or row["language"] != "en":
            raise ValueError("Caller changed")
        stem = row["id"]
        dest = folder / (stem + ".json")
        expected = list(cases(row))
        if dest.exists():
            trials = read(dest)
        else:
            trials = []
            pcm = read_pcm(caller)
            for edit, pack, gold in expected:
                signal, events = replay(engine, pack, pcm, 2)
                heard = score_signal(signal, asr, cache, scans)
                path = folder / (stem + "-" + edit + ".wav")
                write_wav(path, signal)
                trace = next(
                    (e for e in reversed(events) if e["kind"] == "grounded"), {}
                )
                body = (
                    pack.docs[gold["source"]]["sections"]["entry"]
                    if gold["source"]
                    else ""
                )
                trials.append(
                    {
                        "edit": edit,
                        "input": row["sha256"],
                        "body": hashlib.sha256(body.encode()).hexdigest(),
                        "gold": gold,
                        "trace": trace,
                        "heard": heard,
                        "wav": path.name,
                        "sha256": file_hash(path),
                    }
                )
            tmp = dest.with_suffix(".partial")
            write_json(tmp, trials)
            tmp.replace(dest)
        passed = {}
        audible = {}
        site = "office" if row["site"] == 0 else "library"
        stats = totals.setdefault(
            site,
            {
                "calls": 0,
                "both_instructions": 0,
                "both_audible": 0,
                "all_edits": 0,
                "conditions": {},
            },
        )
        for (edit, pack, gold), r in zip(expected, trials, strict=True):
            body = (
                pack.docs[gold["source"]]["sections"]["entry"] if gold["source"] else ""
            )
            if (
                edit != r["edit"]
                or gold != r["gold"]
                or r["input"] != row["sha256"]
                or file_hash(folder / r["wav"]) != r["sha256"]
                or hashlib.sha256(body.encode()).hexdigest() != r["body"]
            ):
                raise ValueError("Changed handset recording, handbook or output audio")
            t = r["trace"]
            bound = bool(t) and all(t.get(k) == gold[k] for k in ("source", "version"))
            span = bound and t.get("evidence") == gold["span"]
            heard = (
                abstains(r["heard"])
                if gold["span"] is None
                else value_words(normalize_clock(r["heard"]))
                == value_words(gold["answer"])
            )
            passed[edit] = span and heard
            audible[edit] = heard
            s = stats["conditions"].setdefault(
                edit, {"bound": 0, "span": 0, "spoken": 0, "joint": 0}
            )
            for key, value in (
                ("bound", bound),
                ("span", span),
                ("spoken", heard),
                ("joint", passed[edit]),
            ):
                s[key] += value
        stats["calls"] += 1
        stats["both_instructions"] += passed["strict"] and passed["inherit"]
        stats["both_audible"] += audible["strict"] and audible["inherit"]
        stats["all_edits"] += all(passed.values())
    write_json(
        ROOT / f"results/inheritance-spoken-{arm}.json",
        {"provenance": provenance, "scores": totals},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("parent", "learned"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / (a.arm + "-audio.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        evaluate(a.run, a.arm, a.device)
