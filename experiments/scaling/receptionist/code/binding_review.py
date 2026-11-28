"""Evaluate learned field status under held-out wording, voices and handbook revisions."""

import argparse
import asyncio
import fcntl
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .admission import verify_rows
from .authority_replay import evaluate as earlier_audio
from .binding_callers import SPLIT
from .carrier_errors import value_words
from .corpus import DAYS, FIELDS, ROOT, SERVICES, WORK, write_json
from .evidence import SpanPolicy
from .field_binding_data import CONFIG, PRIOR, editions
from .governing_audio import replacement
from .governing_clock_words import normalize_clock
from .hours_review import replay, score_signal
from .inheritance_live import revisions
from .inheritance_review import human
from .listener_review import read
from .measure import abstains, tokens
from .reasoning_data import BASE
from .retrieval import catalogue
from .scope_audio import evaluate as opposing_audio
from .scope_evaluation import scoped
from .scope_support_review import authority, profiles, service
from .session import Receptionist
from .voice import read_pcm
from .voice_text import reply
from .weekday_states import load


def reader_path(run, arm):
    return PRIOR / "copy/reader.pt" if arm == "baseline" else run / arm / "reader.pt"


def written(run, arm, device):
    path = reader_path(run, arm)
    model = SpanPolicy.from_bundle(load(path)).eval().to(device)
    scores = {}
    hashes = {}
    for name, bank in (
        ("previous", PRIOR / "authority-confirmation.pt"),
        *((k, run / (k + ".pt")) for k in ("seen", "crossed", "novel")),
    ):
        hashes[name] = file_hash(bank)
        scores[name] = authority(model, load(bank)["rows"], device)
    sc = PRIOR / "confirmation.pt"
    write_json(
        ROOT / f"results/field-binding-written-{arm}.json",
        {
            "reader": file_hash(path),
            "data": hashes,
            "panels": scores,
            "opposing_rules": scoped(model, load(sc)["rows"], device)["paired"],
        },
    )


def books(row):
    site, day, field = (row[k] for k in ("site", "day", "field"))
    index = 90000 + 15 * site + 5 * field + day
    base, refs = catalogue("development", index, 1)
    src = refs[site][0]
    for version, data in enumerate(editions("novel", index, read(CONFIG)), 11):
        if (data["day"], data["field"]) != (day, field):
            raise ValueError("Question and schedule do not match")
        span = data["spans"][field]
        gold = {
            "source": src,
            "version": version,
            "span": span,
            "answer": reply(field, span["value"] if span else None),
        }
        yield data["edit"], replacement(base, gold, data["body"], version), gold
    empty, _ = catalogue("development", index, 15, condition="empty")
    yield (
        "empty",
        empty,
        {"source": None, "version": None, "span": None, "answer": reply(field, None)},
    )


def spoken(run, arm, device):
    root = WORK / "callers" / SPLIT
    rows = read(root / "manifest.json")
    verify_rows(SPLIT, "input", rows)
    dest = run / "new-callers" / arm
    scans = dest / "asr-input"
    scans.mkdir(parents=True, exist_ok=True)
    engine = Receptionist(
        BASE / "listener.pt",
        BASE / "retrieval.pt",
        reader_path(run, arm),
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    prov = {
        "weights": engine.checkpoints,
        "manifest": file_hash(root / "manifest.json"),
        "design": file_hash(CONFIG),
        "generator": file_hash(ROOT / "code/field_binding_data.py"),
        "review": file_hash(Path(__file__)),
    }
    marker = dest / "provenance.json"
    if marker.exists() and read(marker) != prov:
        raise ValueError("Changed spoken evaluation")
    write_json(marker, prov)
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    cache, counts, totals = {}, defaultdict(Counter), Counter()
    for row in rows:
        record = dest / (row["id"] + ".json")
        trials = read(record) if record.exists() else []
        expected = list(books(row))
        if record.exists() and len(trials) != len(expected):
            raise ValueError("Incomplete call")
        passed = []
        for i, (edit, book, gold) in enumerate(expected):
            body = (
                book.docs[gold["source"]]["sections"]["entry"] if gold["source"] else ""
            )
            info = {
                "input": row["sha256"],
                "body": hashlib.sha256(body.encode()).hexdigest(),
                "edit": edit,
                "gold": gold,
            }
            wav = dest / (row["id"] + "-" + edit + ".wav")
            if not record.exists():
                sound, events = replay(engine, book, read_pcm(root / row["wav"]), 2)
                write_wav(wav, sound)
                trials.append(
                    {
                        **info,
                        "trace": [e for e in events if e["kind"] == "grounded"],
                        "heard": score_signal(sound, asr, cache, scans),
                        "wav": wav.name,
                        "sha256": file_hash(wav),
                    }
                )
            result = trials[i]
            if (
                any(result[k] != v for k, v in info.items())
                or file_hash(wav) != result["sha256"]
            ):
                raise ValueError("Mismatched caller, edition or playout")
            trace = result["trace"][0] if len(result["trace"]) == 1 else {}
            heard = normalize_clock(result["heard"])
            bound = bool(trace) and all(
                trace.get(k) == gold[k] for k in ("source", "version")
            )
            exact = bound and trace.get("evidence") == gold["span"]
            audible = (
                value_words(heard) == value_words(gold["answer"])
                if gold["span"]
                else abstains(heard)
            )
            passed.append(exact and audible)
            counts[edit].update(
                calls=1,
                correct_source=bound,
                correct_span=exact,
                audible_value=audible,
                joint=passed[-1],
                exact_transcript=tokens(heard) == tokens(gold["answer"]),
            )
            if i == 0:
                for k, label in (("field", FIELDS), ("day", DAYS), ("site", SERVICES)):
                    totals["recognized_" + k] += trace.get(k) == label[row[k]]
        totals.update(
            recordings=1, all_four_edits=all(passed[:4]), all_five=all(passed)
        )
        if not record.exists():
            staging = record.with_suffix(".partial")
            write_json(staging, trials)
            staging.replace(record)
    write_json(
        ROOT / f"results/field-binding-callers-{arm}.json",
        {"provenance": prov, "by_edit": dict(counts), "total": totals},
    )


def review(run, arm, panel, device):
    path = reader_path(run, arm)
    if panel == "written":
        return written(run, arm, device)
    if panel == "new-callers":
        return spoken(run, arm, device)
    tag = "binding-" + arm
    if panel == "browser":
        return asyncio.run(
            revisions(
                run,
                device,
                path,
                run / "browser" / arm,
                profiles,
                service,
                "field-binding-browser-" + arm,
            )
        )
    if panel == "human":
        return human(run, tag, path, device)
    link = run / tag
    if not link.exists():
        link.symlink_to(path.parent.resolve(), target_is_directory=True)
    if (link / "reader.pt").resolve() != path.resolve():
        raise ValueError("Wrong replay checkpoint")
    if panel == "opposing":
        return opposing_audio(run, tag, device)
    return earlier_audio(run, tag, device)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("baseline", "admission", "copy", "factored"))
    p.add_argument(
        "panel",
        choices=("written", "new-callers", "earlier", "opposing", "human", "browser"),
    )
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / (a.arm + "-" + a.panel + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        review(a.run, a.arm, a.panel, a.device)
