"""Let speech choose the branch while handbook schedules move between three stable sources."""

import argparse
import fcntl
from collections import Counter
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .admission import verify_rows
from .carrier_errors import value_words
from .clock_roles_calls import reader_path
from .clock_roles_data import editions
from .corpus import FIELDS, ROOT, SERVICES, WORK, write_json
from .governing_audio import replacement
from .governing_clock_words import normalize_clock
from .hours_review import replay, score_signal
from .listener_review import read
from .measure import abstains, tokens
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN
from .retrieval import catalogue
from .session import Receptionist
from .telephone_eval import path_for
from .voice import read_pcm
from .voice_text import reply

EPISODE = 970000
SPLIT = "development-field-binding"


def entries():
    selected, used = [], set()
    for i in range(240):
        rows = [
            r
            for r in editions("development", EPISODE + i * 2, "fresh")
            if r["role"] == 1
        ]
        current = rows[0]
        values = {s["value"] for s in current["full"]}
        if (
            not current["active"][2]
            or all(r["active"][2] for r in rows)
            or used & values
        ):
            continue
        documents = {}
        lines = current["body"].removesuffix(".").split(". ")
        for f in (None, 0, 1, 2):
            text = list(lines)
            if f is not None:
                idx = current["order"].index(f)
                retired = next(r for r in rows if not r["active"][f])
                text[idx] = retired["body"].removesuffix(".").split(". ")[idx]
            body = ". ".join(text) + "."
            spans = []
            for j, s in enumerate(current["full"]):
                v = s["value"]
                if body.count(v) != 1:
                    raise ValueError("Missing visible value")
                a = body.index(v)
                spans.append(None if f == j else {"value": v, "span": [a, a + len(v)]})
            documents[f] = body, spans
        selected.append(documents)
        used.update(values)
        if len(selected) == len(SERVICES):
            return selected
    raise ValueError("Could not construct three distinct handbook entries")


def branch_trials(site, field, documents):
    initial, refs = catalogue("development", EPISODE, 1)
    for step, edit in enumerate(("current", "redistributed", "withdrawn", "empty")):
        if edit == "empty":
            empty, _ = catalogue("development", EPISODE, 1, condition="empty")
            yield edit, empty, {"source": None, "version": None, "span": None}
            continue
        pack = initial
        for i in range(len(SERVICES)):
            source = refs[i][0]
            chosen = (i + int(edit != "current")) % len(SERVICES)
            missing = field if i == site and edit == "withdrawn" else None
            body, spans = documents[chosen][missing]
            version = 81 + min(step, 1) + int(missing is not None)
            ref = {"source": source, "version": version, "span": spans[field]}
            pack = replacement(pack, ref, body, version)
            if i == site:
                gold = ref
        yield edit, pack, gold


def evaluate(run, arm, device):
    engine = Receptionist(
        path_for(PARENT_RUN, "lexical"),
        BASE / "retrieval.pt",
        reader_path(run, arm),
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    manifest = WORK / "callers" / SPLIT / "manifest.json"
    rows = read(manifest)
    verify_rows(SPLIT, "input", rows)
    documents = entries()
    dest = run / "branches" / arm
    scans = dest / "asr"
    scans.mkdir(exist_ok=True, parents=True)
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    cache, records = {}, []
    for r in rows:
        if r["language"] != "en" or r["split"] != SPLIT:
            raise ValueError("Caller is outside the admitted English development set")
        pcm = read_pcm(manifest.parent / r["wav"])
        for edit, pack, gold in branch_trials(r["site"], r["field"], documents):
            sound, events = replay(engine, pack, pcm, 2)
            wav = dest / (r["id"] + "-" + edit + ".wav")
            write_wav(wav, sound)
            heard = score_signal(sound, asr, cache, scans)
            turns = [e for e in events if e["kind"] == "grounded"]
            event = turns[0] if len(turns) == 1 else {}
            expected = reply(
                r["field"], gold["span"]["value"] if gold["span"] else None
            )
            bound = bool(event) and all(
                event.get(k) == gold[k] for k in ("source", "version")
            )
            spans = bound and "evidence" in event and event["evidence"] == gold["span"]
            sites = event.get("site") == SERVICES[r["site"]]
            fields = event.get("field") == FIELDS[r["field"]]
            audible = (
                (value_words(normalize_clock(heard)) == value_words(expected))
                if gold["span"]
                else abstains(heard)
            )
            records.append(
                {
                    "caller": r["id"],
                    "input": r["sha256"],
                    "site": r["site"],
                    "field": r["field"],
                    "edit": edit,
                    "expected": expected,
                    "gold": gold,
                    "heard": heard,
                    "audio": file_hash(wav),
                    "grounded": turns,
                    "score": {
                        "site": sites,
                        "field": fields,
                        "source_version": bound,
                        "spans": spans,
                        "audible": audible,
                        "exact_transcript": tokens(normalize_clock(heard))
                        == tokens(expected),
                        "joint": sites and fields and spans and audible,
                    },
                }
            )
    out = dest / "turns.json"
    write_json(out, records)
    grouped = {}
    for edit in ("current", "redistributed", "withdrawn", "empty"):
        chosen = [r for r in records if r["edit"] == edit]
        tally = Counter()
        for trial in chosen:
            tally.update(trial["score"])
        grouped[edit] = {"turns": len(chosen), **tally}
    write_json(
        ROOT / f"results/clock-roles-branches-{arm}.json",
        {
            "weights": engine.checkpoints,
            "code": file_hash(Path(__file__)),
            "manifest": file_hash(manifest),
            "audio_roles": "learned site and field, no override",
            "scenarios": grouped,
            "complete_callers": sum(
                all(t["score"]["joint"] for t in records if t["caller"] == r["id"])
                for r in rows
            ),
            "callers": len(rows),
            "traces": file_hash(out),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("start", "broad-cross"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / ("branches-" + a.arm + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        evaluate(a.run, a.arm, a.device)
