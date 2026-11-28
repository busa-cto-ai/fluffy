"""Withdraw one time at a time during recorded English telephone requests for both hours."""

import argparse
import fcntl
import hashlib
from collections import Counter
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .binding_review import reader_path
from .corpus import ROOT, WORK, write_json
from .default_rule_audio import HOURS
from .field_binding_data import CONFIG, editions
from .governing_audio import replacement
from .governing_clock_words import normalize_clock
from .hours_data import HUMAN
from .hours_review import controlled_slots, replay, score, score_signal
from .listener_review import read
from .reasoning_data import BASE
from .retrieval import catalogue
from .session import Receptionist
from .voice import read_pcm
from .voice_text import UNKNOWN, reply


def books(i):
    idx = 95300 + i
    base, refs = catalogue("development", idx, 1)
    source = refs[0][0]
    # Each caller has an independent handbook; all expressions are trained but their combinations are reserved.
    live, withdrawn, *_ = editions("crossed", idx, read(CONFIG))
    on, off = (r["body"].removesuffix(".").split(". ") for r in (live, withdrawn))
    for version, (edit, missing) in enumerate(
        (("current", None), ("opening-withdrawn", 0), ("closing-withdrawn", 1)), 31
    ):
        lines = [off[j] if f == missing else on[j] for j, f in enumerate(live["order"])]
        body = ". ".join(lines) + "."
        spans = {}
        for j, name in enumerate(("opening", "closing")):
            v = live["values"][j]
            start = body.index(v)
            spans[name] = (
                None if missing == j else {"span": [start, start + len(v)], "value": v}
            )
        words = (
            UNKNOWN
            if missing is not None
            else " ".join(reply(j, v) for j, v in enumerate(live["values"][:2]))
        )
        gold = {"source": source, "version": version, "spans": spans, "text": words}
        yield edit, replacement(base, gold, body, version), gold
    empty, _ = catalogue("development", idx, 34, condition="empty")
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


def run_calls(run, arm, device):
    dest = run / "telephone-withdrawals" / arm
    scans = dest / "asr-input"
    scans.mkdir(exist_ok=True, parents=True)
    engine = Receptionist(
        HOURS / "listener.pt",
        BASE / "retrieval.pt",
        reader_path(run, arm),
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    native = engine.slots
    engine.slots = lambda seq: controlled_slots(native, "learned-scoped", seq)
    prov = {
        "weights": engine.checkpoints,
        "human": file_hash(HUMAN),
        "design": file_hash(CONFIG),
        "evaluation": file_hash(Path(__file__)),
        "generator": file_hash(ROOT / "code/field_binding_data.py"),
    }
    marker = dest / "provenance.json"
    if marker.exists() and read(marker) != prov:
        raise ValueError("Changed telephone evaluation")
    write_json(marker, prov)
    rows = read(HUMAN)["rows"]
    if len({r["speaker"] for r in rows}) != len(rows):
        raise ValueError("Repeated telephone speaker")
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    cache, counts, totals = {}, {}, Counter()
    for i, r in enumerate(rows):
        path = WORK / "human-fields/clips" / (r["id"] + ".wav")
        if file_hash(path) != r["wav_sha256"] or r["language"] != "en":
            raise ValueError("Changed spoken request")
        record = dest / (r["id"] + ".json")
        trials = read(record) if record.exists() else []
        if record.exists() and len(trials) != 4:
            raise ValueError("Incomplete record")
        passed = []
        for j, (edit, pack, gold) in enumerate(books(i)):
            body = (
                pack.docs[gold["source"]]["sections"]["entry"] if gold["source"] else ""
            )
            info = {
                "input": r["wav_sha256"],
                "gold": gold,
                "edit": edit,
                "body": hashlib.sha256(body.encode()).hexdigest(),
            }
            wav = dest / (r["id"] + "-" + edit + ".wav")
            if not record.exists():
                sound, events = replay(engine, pack, read_pcm(path), 2)
                write_wav(wav, sound)
                trials.append(
                    {
                        **info,
                        "events": [e for e in events if e["kind"] == "grounded"],
                        "wav": wav.name,
                        "sha256": file_hash(wav),
                        "heard": score_signal(sound, asr, cache, scans),
                    }
                )
            t = trials[j]
            if any(t[k] != v for k, v in info.items()) or file_hash(wav) != t["sha256"]:
                raise ValueError("Source revision or recording changed")
            result = score(normalize_clock(t["heard"]), t["events"], gold)
            trace = t["events"][0] if len(t["events"]) == 1 else {}
            two = trace.get("field") == "hours"
            spans = (
                result["one_turn"]
                and result["source_version"]
                and trace.get("field_evidence") == gold["spans"]
            )
            passed.append(spans and result["audible"])
            counts.setdefault(edit, Counter()).update(
                calls=1,
                recognized=two,
                correct_source=result["source_version"],
                exact_spans=spans,
                audible=result["audible"],
                joint=passed[-1],
            )
        if not record.exists():
            staging = record.with_suffix(".partial")
            write_json(staging, trials)
            staging.replace(record)
        totals.update(
            callers=1, complete=all(passed), all_three_nonempty=all(passed[:3])
        )
    write_json(
        ROOT / f"results/field-binding-telephone-{arm}.json",
        {"provenance": prov, "scores": counts, "total": totals},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("baseline", "copy", "factored"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / ("telephone-withdrawals-" + a.arm + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_calls(a.run, a.arm, a.device)
