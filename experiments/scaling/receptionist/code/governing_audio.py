"""Verify the rule decision through retrieval, actual generated speech and independent ASR."""

import argparse
import fcntl
import hashlib
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash
from src.context import Pack

from .admission import verify_rows
from .carrier_errors import value_words
from .corpus import ROOT, WORK, write_json
from .default_rule_audio import HOURS, fresh_books
from .default_rule_exceptions import cases
from .field_pairs import SPLITS
from .hours_data import HUMAN
from .hours_review import controlled_slots, replay, score, score_signal
from .listener_review import read
from .measure import abstains, tokens
from .reasoning_data import BASE
from .session import Receptionist
from .voice import read_pcm


def replacement(pack, ref, body, version):
    docs = [
        dict(d, version=version, sections={"entry": body})
        if d["id"] == ref["source"]
        else d
        for d in pack.docs.values()
    ]
    return Pack({"scope": pack.scope, "documents": docs})


def paragraph(pack, gold):
    source = gold["source"]
    if source is None:
        return pack, gold
    doc = pack.docs[source]
    sentences = []
    for sentence in doc["sections"]["entry"].rstrip(".").split(". "):
        name, separator, facts = sentence.partition(": ")
        if separator:
            sentences.append(name)
            sentences.extend(s[:1].upper() + s[1:] for s in facts.split(", "))
        else:
            sentences.append(sentence)
    body = ". ".join(sentences) + "."
    ref = dict(gold, version=gold["version"] + 100)
    if gold["span"]:
        val = gold["span"]["value"]
        if body.count(val) != 1:
            raise ValueError("Ambiguous gold span after paragraph rewrite")
        a = body.index(val)
        ref["span"] = {"value": val, "span": [a, a + len(val)]}
    return replacement(pack, ref, body, ref["version"]), ref


def weekday_books(row):
    ordinary = None
    for edit, original, ref in cases(row["day"], row["field"]):
        if edit == "default":
            ordinary = ref
        for layout in ("inline", "paragraph"):
            book, gold = (
                paragraph(original, ref) if layout == "paragraph" else (original, ref)
            )
            yield layout, edit, book, gold
        if edit == "deleted":
            source = ref["source"]
            entry = original.docs[source]["sections"]["entry"]
            instruction = "A listed day replaces the weekday entry in full."
            if entry.count(instruction) != 1 or ordinary is None:
                raise ValueError("Expected one explicit replacement instruction")
            body = entry.replace(
                instruction,
                "For a listed day, use the ordinary weekday value for any detail its entry does not change.",
            )
            val = ordinary["span"]["value"]
            if body.count(val) != 1:
                raise ValueError("Ambiguous inherited weekday value")
            start = body.index(val)
            gold = dict(
                ref,
                version=ref["version"] + 200,
                span={"span": [start, start + len(val)], "value": val},
                answer=ordinary["answer"],
            )
            yield (
                "inheritance",
                "inherit",
                replacement(original, gold, body, gold["version"]),
                gold,
            )


def run_panel(run, arm, panel, device):
    summary = read(ROOT / "results/governing-rule-training.json")
    previous = Path("runs/receptionist-default-rules-01/mixed/reader.pt")
    reader = previous if arm == "previous" else run / arm / "reader.pt"
    if file_hash(reader) != summary[arm]["reader"]:
        raise ValueError("Reader export changed")
    human = panel == "human"
    listener = HOURS / "listener.pt" if human else BASE / "listener.pt"
    engine = Receptionist(
        listener,
        BASE / "retrieval.pt",
        reader,
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    if human:
        native = engine.slots
        engine.slots = lambda seq: controlled_slots(native, "learned-scoped", seq)
        callers = read(HUMAN)["rows"]
    else:
        split = SPLITS["paired"]
        root = WORK / "callers" / split
        recorded = read(root / "manifest.json")
        verify_rows(split, "input", recorded)
        callers = [r for r in recorded if r["site"] == 0]
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    folder = run / "spoken" / arm / panel
    folder.mkdir(parents=True, exist_ok=True)
    scans = folder / "asr-input"
    scans.mkdir(exist_ok=True)
    provenance = {
        "weights": engine.checkpoints,
        "script": file_hash(Path(__file__)),
        "case_generator": file_hash(
            ROOT
            / (
                "code/default_rule_audio.py"
                if human
                else "code/default_rule_exceptions.py"
            )
        ),
        "reader_architecture": file_hash(ROOT / "code/governing_reader.py"),
        "replay": file_hash(ROOT / "code/hours_review.py"),
    }
    marker = folder / "provenance.json"
    if marker.exists() and read(marker) != provenance:
        raise ValueError("Use a fresh replay folder")
    write_json(marker, provenance)
    transcripts = {}
    records = []
    for i, row in enumerate(callers):
        target = folder / (row["id"] + ".json")
        path = (
            WORK / "human-fields/clips" / (row["id"] + ".wav")
            if human
            else root / row["wav"]
        )
        digest = file_hash(path)
        if digest != row.get("wav_sha256", row.get("sha256")):
            raise ValueError("Changed caller recording")
        if target.exists():
            old = read(target)
            if not all(r["input_sha256"] == digest for r in old):
                raise ValueError("Changed scored audio input")
            records.extend(old)
            continue
        pcm = read_pcm(path)
        edits = (
            (("human", cond, book, gold) for cond, book, gold in fresh_books(i))
            if human
            else weekday_books(row)
        )
        batch = []
        for layout, edit, book, gold in edits:
            sound, events = replay(engine, book, pcm, 2)
            trace = next((e for e in reversed(events) if e["kind"] == "grounded"), {})
            heard = score_signal(sound, asr, transcripts, scans)
            if human:
                result = score(heard, events, gold)
                bound, span, audible, exact = (
                    result[k]
                    for k in (
                        "source_version",
                        "two_spans",
                        "audible",
                        "exact_sentence",
                    )
                )
                if not gold["spans"] or None in gold["spans"].values():
                    span = bound and trace.get("label") == "I don't know."
            else:
                bound = (
                    bool(trace)
                    and trace.get("source") == gold["source"]
                    and trace.get("version") == gold["version"]
                )
                span = bound and trace.get("evidence") == gold["span"]
                audible = (
                    value_words(heard) == value_words(gold["answer"])
                    if gold["span"]
                    else abstains(heard)
                )
                exact = (
                    tokens(heard) == tokens(gold["answer"])
                    if gold["span"]
                    else abstains(heard)
                )
            wav = folder / (row["id"] + "-" + layout + "-" + edit + ".wav")
            write_wav(wav, sound)
            src = gold["source"]
            body_hash = (
                hashlib.sha256(book.docs[src]["sections"]["entry"].encode()).hexdigest()
                if src
                else None
            )
            batch.append(
                {
                    "id": row["id"],
                    "input_sha256": digest,
                    "layout": layout,
                    "edit": edit,
                    "gold": gold,
                    "body_sha256": body_hash,
                    "trace": trace,
                    "heard": heard,
                    "wav": wav.name,
                    "sha256": file_hash(wav),
                    "bound": bound,
                    "span": span,
                    "audible": audible,
                    "exact_sentence": exact,
                }
            )
        tmp = target.with_suffix(".partial")
        write_json(tmp, batch)
        tmp.replace(target)
        records.extend(batch)
    return records


def summarize(records):
    summary = {}
    for layout in sorted({r["layout"] for r in records}):
        rows = [r for r in records if r["layout"] == layout]
        edits = {}
        for edit in sorted({r["edit"] for r in rows}):
            subset = [r for r in rows if r["edit"] == edit]
            edits[edit] = {
                "calls": len(subset),
                **{
                    k: sum(r[k] for r in subset)
                    for k in ("bound", "span", "audible", "exact_sentence")
                },
            }
        groups = {}
        for r in rows:
            groups.setdefault(r["id"], []).append(r)
        perfect = [
            k for k, rs in groups.items() if all(t["span"] and t["audible"] for t in rs)
        ]
        summary[layout] = {
            "conditions": edits,
            "perfect": len(perfect),
            "callers": len(groups),
        }
        if layout == "human":
            summary[layout]["both_editions"] = sum(
                all(
                    t["span"] and t["audible"]
                    for t in rs
                    if t["edit"] in ("original", "revised")
                )
                for rs in groups.values()
            )
            summary[layout]["heard_both_fields"] = sum(
                rs[0]["trace"].get("field") == "hours" for rs in groups.values()
            )
        if perfect:
            summary[layout]["example"] = groups[perfect[0]]
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--arm", required=True, choices=("previous", "latent", "supervised"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / (a.arm + "-audio.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        scores = {}
        for panel in ("weekdays", "human"):
            scores.update(summarize(run_panel(a.run, a.arm, panel, a.device)))
        write_json(ROOT / f"results/governing-rule-spoken-{a.arm}.json", scores)


if __name__ == "__main__":
    main()
