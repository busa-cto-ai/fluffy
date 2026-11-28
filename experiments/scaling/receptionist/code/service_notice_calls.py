"""Ask the current reader and its parent the same questions about public notices."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .admission import verify_rows
from .carrier_errors import value_words
from .corpus import DAYS, FIELDS, ROOT, SERVICES, WORK, write_json
from .governing_clock_words import normalize_clock
from .hours_review import replay, score_signal
from .listener_review import read
from .measure import abstains
from .mixed_notices import SOURCE
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN
from .retrieval import catalogue
from .service_notices import MANIFEST, panel
from .session import Receptionist
from .telephone_eval import path_for
from .voice import read_pcm
from .voice_text import reply


def trials():
    empty, _ = catalogue("development", 1900000, 1, condition="empty")
    seen = set()
    for row, pack in panel():
        yield row, pack
        key = row["site"], row["day"], row["field"]
        if key not in seen:
            seen.add(key)
            yield (
                row
                | {
                    "view": "empty",
                    "document": "empty",
                    "scope": "empty",
                    "source": None,
                    "version": None,
                    "value": None,
                    "span": None,
                    "body": "",
                },
                empty,
            )


def evaluate(run, arm, device):
    weight = (SOURCE if arm == "factors-37" else run) / arm / "reader.pt"
    engine = Receptionist(
        path_for(PARENT_RUN, "lexical"),
        BASE / "retrieval.pt",
        weight,
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    inputs = WORK / "callers/development"
    people = read(inputs / "manifest.json")
    verify_rows("development", "input", people)
    # Deterministic selection, using the same caller whenever two documents share a query.
    prompts = {}
    for row in sorted(people, key=lambda r: r["id"]):
        prompts.setdefault((row["site"], row["day"], row["field"]), row)
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    folder = run / "published-calls" / arm
    scans = folder / "asr"
    scans.mkdir(parents=True, exist_ok=True)
    cache, rows = {}, []
    totals = defaultdict(Counter)
    for row, pack in trials():
        site, d, f = (row[k] for k in ("site", "day", "field"))
        person = prompts[site, d, f]
        name = f"{row['document']}-{row['view']}-{person['id']}"
        sound, events = replay(engine, pack, read_pcm(inputs / person["wav"]), 2)
        dest = folder / (name + ".wav")
        write_wav(dest, sound)
        heard = score_signal(sound, asr, cache, scans)
        grounded = [ev for ev in events if ev["kind"] == "grounded"]
        ev = grounded[0] if len(grounded) == 1 else {}
        request = (ev.get("site"), ev.get("day"), ev.get("field")) == (
            SERVICES[site],
            DAYS[d],
            FIELDS[f],
        )
        bound = bool(ev) and all(ev.get(k) == row[k] for k in ("source", "version"))
        exact = "evidence" in ev and ev["evidence"] == row["span"]
        expected = reply(f, row["value"])
        supported = row["value"] is not None
        audible = (
            value_words(normalize_clock(heard)) == value_words(expected)
            if supported
            else abstains(heard)
        )
        joint = request and bound and exact and ev.get("label") == expected and audible
        totals[row["view"]].update(
            turns=1,
            request=request,
            bound=bound,
            exact_span=exact,
            plan=ev.get("label") == expected,
            audible=audible,
            joint=joint,
            supported=supported,
            supported_audible=supported and audible,
            supported_joint=supported and joint,
            false_abstention=supported and abstains(heard),
            unsupported_numeric=not supported
            and bool(value_words(normalize_clock(heard))),
        )
        rows.append(
            {k: v for k, v in row.items() if k not in ("body", "title")}
            | {
                "input": person["sha256"],
                "caller": person["id"],
                "file": dest.name,
                "sha256": file_hash(dest),
                "expected": expected,
                "heard": heard,
                "events": events,
                "joint": joint,
            }
        )
    details = folder / "turns.json"
    write_json(details, rows)
    write_json(
        ROOT / f"results/mixed-notices-public-calls-{arm}.json",
        {
            "weights": engine.checkpoints,
            "manifest": file_hash(MANIFEST),
            "callers": file_hash(inputs / "manifest.json"),
            "code": file_hash(Path(__file__)),
            "turns": file_hash(details),
            "scores": totals,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("mixed-37", "factors-37"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    evaluate(a.run, a.arm, a.device)
