"""Ask recorded weekday questions while adding, moving or partially deleting an exception."""

import argparse
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash
from src.context import Pack

from .admission import verify_rows
from .carrier_errors import value_words
from .corpus import DAYS, ROOT, WORK, write_json
from .default_rules import document
from .field_pairs import SPLITS
from .hours_review import replay, score_signal
from .listener_review import read
from .measure import abstains, tokens
from .reasoning_data import BASE
from .retrieval import catalogue
from .session import Receptionist
from .voice import read_pcm
from .voice_text import UNKNOWN, reply


def cases(day, field):
    # A single pair of handbooks is shared across voices and fields at each weekday.
    for ep in range(50004 + day * 2400, 52404 + day * 2400, 24):
        family, site, full, keys = document("development", ep, 1, "default")
        other = (day + 1) % len(DAYS)
        special, ordinary = keys[day, field]["value"], keys[other, field]["value"]
        if (
            special != ordinary
            and sum(keys[d, field]["value"] == special for d in range(len(DAYS))) == 1
        ):
            break
    else:
        raise ValueError("No matched weekday exception")
    if family != "exception" or site != "office":
        raise ValueError("Wrong handbook family")
    sentences = full.split(". ")
    pos = next(i for i, s in enumerate(sentences) if DAYS[day] in s)
    sentence = sentences[pos].rstrip(".")
    prefix, entries = sentence.split(": ")
    stripped = [p for p in entries.split(", ") if special not in p]

    def replace(value):
        return (
            ". ".join(
                [
                    s.rstrip(".")
                    for s in sentences[:pos]
                    + ([value] if value else [])
                    + sentences[pos + 1 :]
                ]
            )
            + "."
        )

    variants = (
        ("default", replace(None), ordinary),
        ("exception", full, special),
        ("other-day", replace(sentence.replace(DAYS[day], DAYS[other])), ordinary),
        ("deleted", replace(prefix + ": " + ", ".join(stripped)), None),
        ("empty", "", None),
    )
    for version, (condition, body, wanted) in enumerate(variants, 1):
        pack, gold = catalogue("development", ep, version)
        source = gold[0][0]
        docs = (
            [
                dict(d, sections={"entry": body}) if source == d["id"] else d
                for d in pack.docs.values()
            ]
            if body
            else []
        )
        span = None
        if wanted:
            start = body.index(wanted)
            span = {"value": wanted, "span": [start, start + len(wanted)]}
        yield (
            condition,
            Pack({"scope": pack.scope, "documents": docs}),
            {
                "source": source if docs else None,
                "version": version if docs else None,
                "span": span,
                "answer": reply(field, wanted),
            },
        )


def evaluate(run, device):
    split = SPLITS["paired"]
    root = WORK / "callers" / split
    rows = read(root / "manifest.json")
    verify_rows(split, "input", rows)
    calls = [r for r in rows if r["site"] == 0]
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    transcripts = {}
    results = {}
    for arm in ("parent", "mixed"):
        reader = BASE / "reader.pt" if arm == "parent" else run / arm / "reader.pt"
        if (
            arm == "mixed"
            and file_hash(reader)
            != read(ROOT / "results/default-rule-training.json")[arm]["reader"]
        ):
            raise ValueError("Unverified reader")
        engine = Receptionist(
            BASE / "listener.pt",
            BASE / "retrieval.pt",
            reader,
            BASE / "voice.pt",
            device,
            reader_query="top1",
            assets=BASE,
        )
        folder = run / "exceptions" / arm
        folder.mkdir(exist_ok=True, parents=True)
        scans = folder / "asr-input"
        scans.mkdir(exist_ok=True)
        records = []
        for row in calls:
            pcm = read_pcm(root / row["wav"])
            for cond, pack, gold in cases(row["day"], row["field"]):
                sound, events = replay(engine, pack, pcm, 2)
                heard = score_signal(sound, asr, transcripts, scans)
                path = folder / (row["id"] + "-" + cond + ".wav")
                write_wav(path, sound)
                trace = next(
                    (e for e in reversed(events) if e["kind"] == "grounded"), {}
                )
                source = (
                    bool(trace)
                    and trace.get("source") == gold["source"]
                    and trace.get("version") == gold["version"]
                )
                correct = (
                    value_words(heard) == value_words(gold["answer"])
                    if gold["span"]
                    else abstains(heard)
                )
                records.append(
                    {
                        "id": row["id"],
                        "condition": cond,
                        "caller": row["text"],
                        "caller_sha256": row["sha256"],
                        "wav": path.name,
                        "sha256": file_hash(path),
                        "gold": gold,
                        "transcript": heard,
                        "trace": trace,
                        "source": source,
                        "span": source and trace.get("evidence") == gold["span"],
                        "audible": correct,
                        "exact_sentence": tokens(heard) == tokens(gold["answer"])
                        if gold["answer"] != UNKNOWN
                        else abstains(heard),
                    }
                )
        totals = {}
        for cond in ("default", "exception", "other-day", "deleted", "empty"):
            subset = [r for r in records if r["condition"] == cond]
            totals[cond] = {
                "calls": len(subset),
                **{
                    k: sum(r[k] for r in subset)
                    for k in ("source", "span", "audible", "exact_sentence")
                },
            }
        all_correct = [
            r["id"]
            for r in calls
            if all(t["audible"] and t["span"] for t in records if t["id"] == r["id"])
        ]
        results[arm] = {
            "scores": totals,
            "all_five": len(all_correct),
            "weights": engine.checkpoints,
            "example": [
                r for r in records if all_correct and r["id"] == all_correct[0]
            ],
        }
        write_json(folder / "traces.json", records)
        del engine
    write_json(ROOT / "results/default-rule-exceptions.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    evaluate(args.run, args.device)
