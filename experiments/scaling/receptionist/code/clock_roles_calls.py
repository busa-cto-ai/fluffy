"""Follow separate opening, closing and combined requests through identical role-changing handbooks."""

import argparse
import asyncio
import fcntl
import hashlib
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .clock_roles_data import DESIGN, editions
from .clock_roles_fit import START
from .corpus import ROOT, WORK, write_json
from .governing_audio import replacement
from .hours_review import controlled_slots, replay, score_signal
from .listener_review import read
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN, inputs, outcome
from .retrieval import catalogue
from .schedule_voice_calls import roster
from .session import Receptionist
from .telephone_browser import replay_editions
from .telephone_eval import path_for
from .telephone_views_eval import panels
from .telephone_views_reader import move_status
from .voice import read_pcm
from .voice_text import UNKNOWN, reply

ARMS = ("start", "narrow-repeat", "broad-cross")
CALLER = "0ade4b6adcf941f0"


def schedule(episode):
    base, refs = catalogue("development", episode, 1)
    source = refs[0][0]
    for version, row in enumerate(editions("development", episode, "fresh"), 71):
        spans = dict(zip(("opening", "closing"), row["gold"][:2], strict=True))
        text = (
            " ".join(reply(j, s["value"]) for j, s in enumerate(spans.values()))
            if all(spans.values())
            else UNKNOWN
        )
        ref = {"source": source, "version": version, "spans": spans, "text": text}
        name = ("early", "late")[row["role"]] + "-" + row["edit"]
        yield name, replacement(base, ref, row["body"], version), ref
    empty, _ = catalogue("development", episode, 79, condition="empty")
    yield (
        "empty",
        empty,
        {
            "source": None,
            "version": None,
            "spans": {"opening": None, "closing": None},
            "text": UNKNOWN,
        },
    )


def books():
    cfg = read(DESIGN)
    for i in range(cfg["speech_books"]):
        episode = cfg["speech_start"] + 2 * i
        yield "fresh", str(episode), list(schedule(episode))
    known = {
        "f39aaffdd5d046b1": "closing-withdrawn",
        "9e05bd9ca9564089": "opening-withdrawn",
    }
    for _, r, _, edits, _ in panels(True):
        if r["id"] in known:
            for edit, pack, gold in edits:
                if edit == known[r["id"]]:
                    yield (
                        "diagnostic",
                        r["id"],
                        [(edit + "-moved", *move_status(pack, gold))],
                    )


def summarize(rows):
    by_field = defaultdict(Counter)
    all_questions = defaultdict(list)
    all_editions = defaultdict(list)
    for r in rows:
        c = by_field[r["requested"]]
        s = r["score"]
        missing = s["expected"] == UNKNOWN
        c.update(
            calls=1,
            joint=s["joint"],
            bound=s["source_version"],
            exact_spans=s["exact_spans"],
            heard_requested_field=s["field_correct"],
            audible=s["audible"],
            unsupported=missing,
            spoke_value_without_support=missing and s["spoke_value"],
            supported=not missing,
            abstained_on_supported=not missing and s["abstained"],
        )
        all_questions[r["book"], r["edit"]].append(s["joint"])
        all_editions[r["book"]].append(s["joint"])
    if any(len(v) != 3 for v in all_questions.values()):
        raise ValueError("Incomplete question triplet")
    return {
        "fields": by_field,
        "fully_correct_editions": sum(all(v) for v in all_questions.values()),
        "editions": len(all_questions),
        "fully_correct_books": sum(all(v) for v in all_editions.values()),
        "books": len(all_editions),
    }


def reader_path(run, arm):
    return START if arm == "start" else run / arm / "reader.pt"


def calls(run, arm, device):
    weights = reader_path(run, arm)
    engine = Receptionist(
        path_for(PARENT_RUN, "lexical"),
        BASE / "retrieval.pt",
        weights,
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    engine.slots = partial(controlled_slots, engine.slots, "learned-scoped")
    prompts = [(r, p) for r, p in inputs("synthetic") if r["site"] == 0]
    prompts.append(next((r, p) for r, p in roster() if r["id"] == CALLER))
    if [r["field"] for r, _ in prompts] != ["opening", "closing", "hours"] or any(
        r["language"] != "en" or file_hash(p) != r["wav_sha256"] for r, p in prompts
    ):
        raise ValueError("Unexpected English questions")
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    folder = run / "calls" / arm
    cache, scans = {}, folder / "asr"
    scans.mkdir(exist_ok=True, parents=True)
    prov = {
        "weights": engine.checkpoints,
        "design": file_hash(DESIGN),
        "code": file_hash(Path(__file__)),
        "generator": file_hash(ROOT / "code/clock_roles_data.py"),
        "inputs": {r["field"]: file_hash(p) for r, p in prompts},
        "scope": "office supplied",
    }
    marker = folder / "conditions.json"
    if marker.exists() and read(marker) != prov:
        raise ValueError("Replay provenance changed")
    write_json(marker, prov)
    summaries = defaultdict(list)
    book_hashes = {}
    for panel, key, trials in books():
        dest = folder / key
        dest.mkdir(exist_ok=True)
        record = dest / "turns.json"
        reports = read(record) if record.exists() else []
        if record.exists() and len(reports) != len(trials) * 3:
            raise ValueError("Incomplete book")
        for j, (edit, pack, gold) in enumerate(trials):
            body = (
                pack.docs[gold["source"]]["sections"]["entry"] if gold["source"] else ""
            )
            for k, (r, p) in enumerate(prompts):
                requested = r["field"]
                identity = {
                    "book": key,
                    "edit": edit,
                    "requested": requested,
                    "source": gold["source"],
                    "version": gold["version"],
                    "gold": gold["spans"],
                    "input": r["wav_sha256"],
                    "body": hashlib.sha256(body.encode()).hexdigest(),
                }
                wav = dest / (edit + "-" + requested + ".wav")
                if not record.exists():
                    signal, events = replay(engine, pack, read_pcm(p), 2)
                    write_wav(wav, signal)
                    heard = score_signal(signal, asr, cache, scans)
                    reports.append(
                        identity
                        | {
                            "heard": heard,
                            "audio": file_hash(wav),
                            "score": outcome(
                                requested, gold, heard, events, r.get("question_end_s")
                            ),
                            "grounded": [e for e in events if e["kind"] == "grounded"],
                        }
                    )
                saved = reports[j * 3 + k]
                if (
                    any(saved[z] != v for z, v in identity.items())
                    or file_hash(wav) != saved["audio"]
                ):
                    raise ValueError("Saved trial differs")
        if not record.exists():
            tmp = record.with_suffix(".partial")
            write_json(tmp, reports)
            tmp.replace(record)
        summaries[panel].extend(reports)
        book_hashes[key] = file_hash(record)
    write_json(
        ROOT / f"results/clock-roles-calls-{arm}.json",
        {
            "provenance": prov,
            "scores": {p: summarize(v) for p, v in summaries.items()},
            "books": book_hashes,
        },
    )


async def browser(run, arm, device):
    selected = [r for r, _ in roster() if r["id"] == CALLER]
    probes = [
        t
        for t in schedule(read(DESIGN)["speech_start"])
        if t[0]
        in {
            "early-current",
            "late-current",
            "late-opening-withdrawn",
            "late-closing-withdrawn",
            "empty",
        }
    ]
    result = await replay_editions(
        PARENT_RUN,
        "lexical",
        device,
        selected,
        probes,
        BASE / "voice.pt",
        run / "paced" / arm,
        reader=reader_path(run, arm),
    )
    write_json(ROOT / f"results/clock-roles-browser-{arm}.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--browser", action="store_true")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / f"calls-{a.arm}-{a.browser}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if a.browser:
            asyncio.run(browser(a.run, a.arm, a.device))
        else:
            calls(a.run, a.arm, a.device)
