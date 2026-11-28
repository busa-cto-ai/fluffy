"""Replay human requests with independent branch schedules, reader swaps and deletions."""

import argparse
import fcntl
import hashlib
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash
from src.context import Pack

from .corpus import FIELDS, ROOT, WORK, write_json
from .default_rules import document
from .hours_data import HUMAN
from .hours_review import controlled_slots, handbooks, replay, score, score_signal
from .listener_review import read
from .reasoning_data import BASE
from .retrieval import catalogue
from .session import Receptionist
from .voice import read_pcm
from .voice_text import UNKNOWN, reply

HOURS = Path("runs/receptionist-human-hours-01")
ARMS = ("parent", "rehearsal", "mixed")


def fresh_books(index):
    # One independent office catalogue per caller. There is no caller-specific training.
    ep = 24000 + 24 * index
    missing = index % 2
    for condition, revision in (
        ("original", 1),
        ("revised", 2),
        ("deleted", 3),
        ("empty", 4),
    ):
        catalog, reference = catalogue("development", ep, revision)
        source = reference[0][0]
        _, site, body, keys = document(
            "development", ep, 2 if revision == 2 else 1, "default"
        )
        if site != "office":
            raise ValueError("Expected the authorized branch office")
        lo, hi = body.index(": ") + 2, len(body) - 1
        if condition == "deleted":
            start, end = keys[0, missing]["span"]
            fields = body[lo:hi].split(", ")
            keep = [v for v in fields if body[start:end] not in v]
            if len(keep) != len(fields) - 1:
                raise ValueError("Delete exactly one field")
            body = body[:lo] + ", ".join(keep) + "."
        docs = []
        if condition != "empty":
            for d in catalog.docs.values():
                if d["title"] == "Office visitor schedule":
                    docs.append(
                        dict(d, sections={"entry": body}) if d["id"] == source else d
                    )
        book = Pack({"scope": catalog.scope, "documents": docs})
        spans = {}
        if docs:
            for i, field in enumerate(FIELDS[:2]):
                if condition == "deleted" and i == missing:
                    spans[field] = None
                else:
                    value = keys[0, i]["value"]
                    start = body.index(value)
                    spans[field] = {"value": value, "span": [start, start + len(value)]}
        text = (
            " ".join(reply(i, spans[f]["value"]) for i, f in enumerate(FIELDS[:2]))
            if condition in ("original", "revised")
            else UNKNOWN
        )
        yield (
            condition,
            book,
            {
                "text": text,
                "spans": spans,
                "source": source if docs else None,
                "version": revision if docs else None,
            },
        )


def run_arm(run, arm, device):
    listener = HOURS / "listener.pt"
    reader = BASE / "reader.pt" if arm == "parent" else run / arm / "reader.pt"
    summary = read(ROOT / "results/default-rule-training.json")
    if file_hash(listener) != read(ROOT / "results/human-hours-training.json")[
        "listener"
    ] or (arm != "parent" and file_hash(reader) != summary[arm]["reader"]):
        raise ValueError("Unexpected study weights")
    engine = Receptionist(
        listener,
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
    dest = run / "audio" / arm
    dest.mkdir(parents=True, exist_ok=True)
    asr_dir = dest / "asr-input"
    asr_dir.mkdir(exist_ok=True)
    fingerprints = {
        "weights": engine.checkpoints,
        "script": file_hash(Path(__file__)),
        "generator": file_hash(ROOT / "code/default_rules.py"),
        "session": file_hash(ROOT / "code/session.py"),
        "panel": file_hash(HUMAN),
        "replay": file_hash(ROOT / "code/hours_review.py"),
    }
    marker = dest / "provenance.json"
    if marker.exists() and read(marker) != fingerprints:
        raise ValueError("Existing renders have different provenance")
    write_json(marker, fingerprints)
    cache = {}
    for i, caller in enumerate(read(HUMAN)["rows"]):
        path = WORK / "human-fields/clips" / (caller["id"] + ".wav")
        if file_hash(path) != caller["wav_sha256"]:
            raise ValueError("Changed caller recording")
        target = dest / (caller["id"] + ".json")
        if target.exists():
            continue
        pcm = read_pcm(path)
        pairs = [("fresh", fresh_books(i))]
        if arm == "mixed":
            pairs.append(("previous", handbooks()))
        records = []
        for panel, books in pairs:
            for cond, book, gold in books:
                sound, events = replay(engine, book, pcm, 2)
                heard = score_signal(sound, asr, cache, asr_dir)
                wav = dest / (caller["id"] + "-" + panel + "-" + cond + ".wav")
                write_wav(wav, sound)
                trace = next(
                    (e for e in reversed(events) if e["kind"] == "grounded"), {}
                )
                records.append(
                    {
                        "id": caller["id"],
                        "input_sha256": caller["wav_sha256"],
                        "panel": panel,
                        "condition": cond,
                        "field": trace.get("field"),
                        "gold": gold,
                        "events": events,
                        "transcript": heard,
                        "wav": wav.name,
                        "sha256": file_hash(wav),
                        "document_sha256": hashlib.sha256(
                            book.docs[gold["source"]]["sections"]["entry"].encode()
                        ).hexdigest()
                        if gold["source"]
                        else None,
                        "scores": score(heard, events, gold),
                    }
                )
        temp = target.with_suffix(".partial")
        write_json(temp, records)
        temp.replace(target)


def report(run):
    outcomes = {}
    aligned = {}
    for arm in ARMS:
        folder = run / "audio" / arm
        records = [
            r
            for caller in read(HUMAN)["rows"]
            for r in read(folder / (caller["id"] + ".json"))
        ]
        for r in records:
            if r["panel"] == "fresh":
                # Hold document, PCM, field and source constant for the three readers.
                key = (r["id"], r["condition"])
                trace = next(
                    e for e in reversed(r["events"]) if e["kind"] == "grounded"
                )
                item = (
                    r["input_sha256"],
                    r["document_sha256"],
                    r["field"],
                    trace["source"],
                    trace.get("version"),
                    trace["day"],
                )
                if aligned.setdefault(key, item) != item:
                    raise ValueError("Unmatched reader arms")
        for panel in sorted({r["panel"] for r in records}):
            rows = [r for r in records if r["panel"] == panel]
            scores = {}
            for cond in sorted({r["condition"] for r in rows}):
                items = [r for r in rows if r["condition"] == cond]
                keys = (
                    "source_version",
                    "two_spans",
                    "planned",
                    "audible",
                    "exact_sentence",
                    "abstained",
                )
                scores[cond] = {
                    "calls": len(items),
                    **{k: sum(r["scores"][k] for r in items) for k in keys},
                }
            hits = [
                {
                    r["id"]
                    for r in rows
                    if r["condition"] == cond
                    and r["scores"]["two_spans"]
                    and r["scores"]["audible"]
                }
                for cond in ("original", "revised")
            ]
            good = sorted(set.intersection(*hits))
            deletions = {}
            for row in rows:
                if row["condition"] in ("partial", "deleted"):
                    group = deletions.setdefault(
                        row["field"], {"n": 0, "abstentions": 0}
                    )
                    group["n"] += 1
                    group["abstentions"] += int(row["scores"]["abstained"])
            outcomes[arm + "-" + panel] = {
                "scores": scores,
                "both_editions_spans_and_spoken": len(good),
                "with_gate": sum(
                    r["field"] == "hours" and r["condition"] == "original" for r in rows
                ),
                "by_requested_field_on_deletion": deletions,
                "example": [r for r in rows if good and r["id"] == good[0]],
                "provenance": read(folder / "provenance.json"),
            }
    write_json(ROOT / "results/default-rule-spoken.json", outcomes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    with (args.run / "audio.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for arm in ARMS:
            run_arm(args.run, arm, args.device)
            print("Verified", arm, flush=True)
        report(args.run)
