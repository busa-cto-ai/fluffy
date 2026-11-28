"""Trace authority decisions through selected handbook, exact spans and generated English speech."""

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

from .admission import verify_rows
from .authority_attention_data import START, design, notices
from .authority_attention_eval import paragraphs
from .carrier_errors import value_words
from .clock_roles_branches import SPLIT
from .clock_roles_branches import evaluate as branches
from .clock_roles_calls import CALLER
from .clock_roles_calls import calls as earlier_calls
from .corpus import FIELDS, ROOT, WORK, write_json
from .governing_audio import replacement
from .governing_clock_words import normalize_clock
from .hours_review import controlled_slots, replay, score_signal
from .listener_review import read
from .measure import abstains, tokens
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN, inputs
from .retrieval import catalogue
from .schedule_voice_calls import roster
from .session import Receptionist
from .telephone_browser import replay_editions
from .telephone_eval import path_for
from .voice import read_pcm
from .voice_text import UNKNOWN, reply

CANDIDATES = ("composed-mean", "composed-attention")


def handbook(panel, book):
    base, refs = catalogue("development", book, 1)
    source = refs[0][0]
    rows = (
        paragraphs(book)
        if panel == "paragraphs"
        else notices("development", book, "composed")
    )
    for version, r in enumerate(rows, 91):
        spans = dict(zip(FIELDS, r["gold"], strict=True))
        text = (
            " ".join(reply(i, s["value"]) for i, s in enumerate(r["gold"][:2]))
            if all(r["gold"][:2])
            else UNKNOWN
        )
        name = f"{r['direction']}-" + (
            "current" if r["current"][r["target"]] else "withdrawn"
        )
        ref = {"source": source, "version": version, "spans": spans, "text": text}
        yield name, replacement(base, ref, r["body"], version), ref
    empty, _ = catalogue("development", book, 1, condition="empty")
    yield (
        "empty",
        empty,
        {
            "source": None,
            "version": None,
            "text": UNKNOWN,
            "spans": dict.fromkeys(FIELDS),
        },
    )


def prompts():
    chosen = [(r, p) for r, p in inputs("synthetic") if r["site"] == 0]
    root = WORK / "callers" / SPLIT
    named = read(root / "manifest.json")
    verify_rows(SPLIT, "input", named)
    r = next(r for r in named if r["site"] == 0 and r["field"] == 2)
    chosen.append((r | {"field": "room", "wav_sha256": r["sha256"]}, root / r["wav"]))
    chosen.append(next((r, p) for r, p in roster() if r["id"] == CALLER))
    if [r["field"] for r, _ in chosen] != [*FIELDS, "hours"] or any(
        r["language"] != "en" or r["wav_sha256"] != file_hash(p) for r, p in chosen
    ):
        raise ValueError("Changed source recordings")
    return chosen


def score(field, ref, events, heard):
    grounded = [e for e in events if e["kind"] == "grounded"]
    ev = grounded[0] if len(grounded) == 1 else {}
    bound = bool(ev) and all(ev.get(k) == ref[k] for k in ("source", "version"))
    if field == "hours":
        exact = ev.get("field_evidence") == {k: ref["spans"][k] for k in FIELDS[:2]}
        expected = ref["text"]
    else:
        span = ref["spans"][field]
        exact = "evidence" in ev and ev["evidence"] == span
        expected = reply(FIELDS.index(field), span["value"] if span else None)
    transcript = normalize_clock(heard)
    said = (
        abstains(transcript)
        if expected == UNKNOWN
        else value_words(transcript) == value_words(expected)
    )
    return {
        "bound": bound,
        "requested": ev.get("field") == field,
        "exact_spans": exact,
        "expected": expected,
        "spoken": said,
        "joint": bound and ev.get("field") == field and exact and said,
        "exact_transcript": tokens(transcript) == tokens(expected),
        "matches_plan": bool(ev) and tokens(transcript) == tokens(ev["label"]),
        "unsupported_value": expected == UNKNOWN and bool(value_words(transcript)),
        "false_abstention": expected != UNKNOWN and abstains(transcript),
    }


def reader_path(run, arm):
    return START if arm == "start" else run / arm / "reader.pt"


def evaluate(run, arm, device):
    reader = reader_path(run, arm)
    engine = Receptionist(
        path_for(PARENT_RUN, "lexical"),
        BASE / "retrieval.pt",
        reader,
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    engine.slots = partial(controlled_slots, engine.slots, "learned-scoped")
    people = prompts()
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    folder = run / "transfer" / arm
    scans = folder / "asr"
    scans.mkdir(exist_ok=True, parents=True)
    prov = {
        "weights": engine.checkpoints,
        "code": file_hash(Path(__file__)),
        "design": design(),
        "prose_generator": file_hash(ROOT / "code/authority_attention_eval.py"),
        "prose_forms": file_hash(ROOT / "data/authority-attention-prose.json"),
        "generator": file_hash(ROOT / "code/authority_attention_data.py"),
        "inputs": {r["field"]: file_hash(p) for r, p in people},
    }
    marker = folder / "conditions.json"
    if marker.exists() and read(marker) != prov:
        raise ValueError("Different transfer replay")
    write_json(marker, prov)
    reports, cache, hashes = {}, {}, {}
    for panel in ("decisions", "paragraphs"):
        counts = defaultdict(Counter)
        for i in range(design()["spoken_books"]):
            book = (
                design()["spoken_start"]
                + 2 * i
                + (10000 if panel == "paragraphs" else 0)
            )
            root = folder / str(book)
            root.mkdir(exist_ok=True)
            record = root / "turns.json"
            saved = read(record) if record.exists() else []
            outcomes = []
            trials = list(handbook(panel, book))
            if record.exists() and len(saved) != 4 * len(trials):
                raise ValueError("Incomplete saved book")
            for j, (edit, pack, ref) in enumerate(trials):
                ok = []
                body = (
                    pack.docs[ref["source"]]["sections"]["entry"]
                    if ref["source"]
                    else ""
                )
                for k, (r, p) in enumerate(people):
                    field = r["field"]
                    identity = {
                        "edit": edit,
                        "ref": ref,
                        "field": field,
                        "input": r["wav_sha256"],
                        "body": hashlib.sha256(body.encode()).hexdigest(),
                    }
                    wav = root / (edit + "-" + field + ".wav")
                    if not record.exists():
                        signal, events = replay(engine, pack, read_pcm(p), 2)
                        write_wav(wav, signal)
                        heard = score_signal(signal, asr, cache, scans)
                        saved.append(
                            identity
                            | {
                                "heard": heard,
                                "audio": file_hash(wav),
                                "events": events,
                                "score": score(field, ref, events, heard),
                            }
                        )
                    t = saved[j * 4 + k]
                    if (
                        any(t[h] != v for h, v in identity.items())
                        or file_hash(wav) != t["audio"]
                    ):
                        raise ValueError("Cached trial changed")
                    s = t["score"]
                    for c in ("all", field):
                        counts[c].update(
                            turns=1,
                            supported=s["expected"] != UNKNOWN,
                            unsupported=s["expected"] == UNKNOWN,
                            **{h: int(v) for h, v in s.items() if h != "expected"},
                        )
                    ok.append(s["joint"])
                outcomes.append(all(ok))
            if not record.exists():
                temp = record.with_suffix(".partial")
                write_json(temp, saved)
                temp.replace(record)
            hashes[str(book)] = file_hash(record)
            counts["complete"].update(
                books=1,
                books_exact=all(outcomes),
                editions=len(outcomes),
                editions_exact=sum(outcomes),
            )
        reports[panel] = counts
    write_json(
        ROOT / f"results/authority-attention-calls-{arm}.json",
        {"conditions": prov, "scores": reports, "books": hashes},
    )


async def paced(run, arm, device):
    start = design()["spoken_start"]
    # Select on source properties alone: opening is edited and closing remains current.
    book = next(
        i
        for i in range(start, start + 300)
        if i % 3 == 0 and next(notices("development", i, "composed"))["current"][1]
    )
    probes = [
        (e, p, r | {"spans": {f: r["spans"][f] for f in FIELDS[:2]}})
        for e, p, r in handbook("decisions", book)
    ]
    person = next(r for r, p in roster() if r["id"] == CALLER)
    result = await replay_editions(
        PARENT_RUN,
        "lexical",
        device,
        [person],
        probes,
        BASE / "voice.pt",
        run / "paced" / arm,
        reader=reader_path(run, arm),
    )
    write_json(
        ROOT / f"results/authority-attention-browser-{arm}.json",
        {"book": book, "playback": result},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("start", *CANDIDATES))
    p.add_argument("task", choices=("transfer", "branches", "earlier", "browser"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / (a.task + "-" + a.arm + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if a.task == "transfer":
            evaluate(a.run, a.arm, a.device)
        elif a.task == "browser":
            asyncio.run(paced(a.run, a.arm, a.device))
        elif a.arm == "start":
            p.error(
                "The earlier starting reader is the recorded clock-roles broad-cross arm"
            )
        elif a.task == "branches":
            branches(a.run, a.arm, a.device)
        else:
            earlier_calls(a.run, a.arm, a.device)
