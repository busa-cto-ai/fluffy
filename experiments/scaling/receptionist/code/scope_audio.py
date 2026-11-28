"""Score the applicable rule through source selection, extraction and generated speech."""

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
from .corpus import ROOT, WORK, inventory, write_json
from .field_pairs import SPLITS
from .governing_audio import replacement
from .governing_clock_words import normalize_clock
from .hours_review import replay, score_signal
from .instruction_scope import DESIGN, editions, vocab
from .listener_review import read
from .measure import abstains
from .reasoning_data import BASE
from .retrieval import catalogue
from .scope_evaluation import checkpoint
from .session import Receptionist
from .voice import read_pcm
from .voice_text import reply


def cases(row, config, vocabulary):
    site, day, f = (row[k] for k in ("site", "day", "field"))
    i = 60000 + 15 * int(row["speaker"] == "am_eric") + 5 * f + day
    ep = 885000 + i
    pack, directory = catalogue("development", ep, 1)
    source, keys = directory[site]
    rows = list(editions("confirmation", i, config, vocabulary))
    allowed = next(r for r in rows if r["allow"] == 1)
    before = allowed["gold"]["value"]
    after = next(
        v
        for v in inventory("development", "opening")
        if v not in allowed["body"] and (before < "12:00") == (v < "12:00")
    )
    a, b = allowed["gold"]["span"]
    rows.append(
        {
            **allowed,
            "edit": "revised",
            "body": allowed["body"][:a] + after + allowed["body"][b:],
            "gold": {"value": after, "span": [a, a + len(after)]},
        }
    )
    for version, r in enumerate(rows, 2):
        if (r["day"], r["field"]) != (day, f):
            raise ValueError("Mismatched question and handbook")
        span = r["gold"]
        target = {
            "source": source,
            "version": version,
            "span": span,
            "answer": reply(f, span["value"] if span else None),
        }
        yield r["edit"], replacement(pack, target, r["body"], version), target
    span = keys[day, f]
    yield (
        "earlier",
        pack,
        {
            "source": source,
            "version": 1,
            "span": span,
            "answer": reply(f, span["value"] if span else None),
        },
    )
    empty, _ = catalogue("development", ep, 8, condition="empty")
    yield (
        "empty",
        empty,
        {"source": None, "version": None, "span": None, "answer": reply(f, None)},
    )


def evaluate(run, arm, device):
    folder = run / "spoken" / arm
    scans = folder / "asr-input"
    scans.mkdir(parents=True, exist_ok=True)
    engine = Receptionist(
        BASE / "listener.pt",
        BASE / "retrieval.pt",
        checkpoint(run, arm),
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    split = SPLITS["paired"]
    caller = WORK / "callers" / split
    rows = read(caller / "manifest.json")
    verify_rows(split, "input", rows)
    prov = {
        "weights": engine.checkpoints,
        "files": {
            p.name: file_hash(p)
            for p in (
                DESIGN,
                ROOT / "data/operator.json",
                ROOT / "data/operator-transfer.json",
                Path(__file__),
                ROOT / "code/instruction_scope.py",
                ROOT / "code/operator_data.py",
                ROOT / "code/scope_reader.py",
                caller / "manifest.json",
            )
        },
    }
    marker = folder / "provenance.json"
    if marker.exists() and read(marker) != prov:
        raise ValueError("Changed speech trial")
    write_json(marker, prov)
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    config, words = read(DESIGN), vocab()
    cache, tally, complete = {}, defaultdict(Counter), Counter()
    for row in rows:
        if row["site"] != 2:
            continue
        path = caller / row["wav"]
        if row["language"] != "en" or file_hash(path) != row["sha256"]:
            raise ValueError("Changed English caller")
        pcm = read_pcm(path)
        manifest = folder / (row["id"] + ".json")
        panel = list(cases(row, config, words))
        trials = read(manifest) if manifest.exists() else []
        if trials and len(trials) != len(panel):
            raise ValueError("Partial replay")
        flags = {}
        for i, (edit, book, gold) in enumerate(panel):
            body = (
                book.docs[gold["source"]]["sections"]["entry"] if gold["source"] else ""
            )
            identity = {
                "input": row["sha256"],
                "edit": edit,
                "gold": gold,
                "body": hashlib.sha256(body.encode()).hexdigest(),
            }
            wav = folder / (row["id"] + "-" + edit + ".wav")
            if len(trials) == i:
                sound, events = replay(engine, book, pcm, 2)
                heard = score_signal(sound, asr, cache, scans)
                write_wav(wav, sound)
                trace = next(
                    (e for e in reversed(events) if e["kind"] == "grounded"), {}
                )
                trials.append(
                    {
                        **identity,
                        "trace": trace,
                        "heard": heard,
                        "wav": wav.name,
                        "sha256": file_hash(wav),
                    }
                )
            t = trials[i]
            if (
                any(t[k] != v for k, v in identity.items())
                or file_hash(wav) != t["sha256"]
            ):
                raise ValueError("Mismatched output")
            trace = t["trace"]
            bound = bool(trace) and all(
                trace.get(k) == gold[k] for k in ("source", "version")
            )
            exact = bound and trace.get("evidence") == gold["span"]
            audible = (
                value_words(normalize_clock(t["heard"])) == value_words(gold["answer"])
                if gold["span"]
                else abstains(t["heard"])
            )
            flags[edit] = exact and audible
            tally[edit].update(
                calls=1,
                bound=int(bound),
                span=int(exact),
                audible=int(audible),
                joint=int(flags[edit]),
            )
        if not manifest.exists():
            partial = manifest.with_suffix(".partial")
            write_json(partial, trials)
            partial.replace(manifest)
        complete["calls"] += 1
        complete["opposites"] += flags["first"] and flags["second"]
        complete["all_scope"] += all(
            flags[k] for k in ("first", "second", "neither", "explicit", "revised")
        )
        complete["all_seven"] += all(flags.values())
    write_json(
        ROOT / f"results/instruction-scope-spoken-{arm}.json",
        {"scores": dict(tally), "complete": complete, "provenance": prov},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("original", "locator", "context", "threshold"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / ("spoken-" + a.arm + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        evaluate(a.run, a.arm, a.device)
