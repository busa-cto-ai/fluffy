"""Compare complete spoken answers across five evidence editions on unchanged recorded requests."""

import argparse
import fcntl
import hashlib
from collections import Counter
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .admission import verify_rows
from .binding_human import books
from .caller_recording import DIRECTORY, TASKS, validate_caller
from .carrier_errors import value_words
from .corpus import ROOT, WORK, write_json
from .governing_audio import replacement
from .governing_clock_words import normalize_clock
from .hours_data import HUMAN
from .hours_review import controlled_slots, replay, score_signal
from .listener_review import read
from .measure import abstains, tokens
from .reasoning_data import BASE
from .retrieval import catalogue
from .session import Receptionist
from .telephone_eval import FRESH, path_for
from .telephone_replay import READER
from .voice import read_pcm
from .voice_text import UNKNOWN, reply

PARENT_RUN = Path("runs/receptionist-telephone-listener-01")
PUBLIC = HUMAN.with_name("dstc11-fields.json")


def inputs(panel):
    if panel == "dstc11":
        for r in read(PUBLIC)["rows"]:
            yield (
                r | {"site": None, "episode": 12000},
                WORK / "recorded-fields/dstc11" / r["wav"],
            )
    elif panel == "local":
        for path in sorted(DIRECTORY.glob("*/*/record.json")):
            r = read(path)
            caller = validate_caller(path.parent.parent.name)
            field, site, prompt = TASKS[path.parent.name]
            if any(
                r[k] != v
                for k, v in {
                    "speaker": caller,
                    "role": "caller",
                    "source": "local-microphone",
                    "task": path.parent.name,
                    "field": field,
                    "site": site,
                    "prompt": prompt,
                    "wav": "caller.wav",
                }.items()
            ):
                raise ValueError("Local recording identity differs")
            episode = 15000 + int(hashlib.sha256(caller.encode()).hexdigest()[:8], 16)
            yield (
                r | {"id": caller + "-" + r["task"], "episode": episode},
                path.parent / "caller.wav",
            )
    elif panel == "telephone":
        for manifest in (HUMAN, FRESH):
            for r in read(manifest)["rows"]:
                yield (
                    r
                    | {
                        "field": "hours",
                        "site": None,
                        "episode": 12000,
                        "split": "development",
                        "cohort": "short" if manifest == HUMAN else "introduced",
                        "question_end_s": (
                            160 + r["start_ms"] + r["duration_ms"] - r["crop_ms"][0]
                        )
                        / 1000,
                    },
                    WORK / "human-fields/clips" / (r["id"] + ".wav"),
                )
    else:
        root = WORK / "callers/development-field-paired"
        rows = read(root / "manifest.json")
        verify_rows(root.name, "input", rows)
        for site, field in ((0, 0), (0, 1), (1, 1), (2, 0)):
            r = next(r for r in rows if r["site"] == site and r["field"] == field)
            yield (
                r
                | {
                    "field": ("opening", "closing")[field],
                    "site": site,
                    "episode": 12000,
                    "wav_sha256": r["sha256"],
                },
                root / r["wav"],
            )


def editions(episode, site):
    base, refs = catalogue("development", 95300 + episode, 1)
    site = 0 if site is None else site
    source = refs[site][0]
    old = list(books(episode))
    revised_id = episode + 1
    while True:
        updated = list(books(revised_id))
        if all(
            old[0][2]["spans"][k]["value"] != updated[0][2]["spans"][k]["value"]
            for k in ("opening", "closing")
        ):
            break
        revised_id += 1
    for version, (edit, entry) in enumerate(
        (
            ("current", old[0]),
            ("revised", updated[0]),
            ("opening-withdrawn", updated[1]),
            ("closing-withdrawn", updated[2]),
        ),
        31,
    ):
        _, template, gold = entry
        body = template.docs[gold["source"]]["sections"]["entry"]
        ref = gold | {"source": source, "version": version}
        yield edit, replacement(base, ref, body, version), ref
    yield "empty", old[3][1], old[3][2]


def outcome(field, gold, heard, events, end=None):
    ground = [e for e in events if e["kind"] == "grounded"]
    lookups = [
        round((e["tick"] + 1) * 0.08, 3) for e in events if e["kind"] == "lookup"
    ]
    audible = normalize_clock(heard)
    result = {
        "lookups_s": lookups,
        "one_after_end": len(lookups) == 1 and lookups[0] >= end
        if end is not None
        else None,
        "turns": len(ground),
        "abstained": abstains(audible),
        "spoke_value": bool(value_words(audible)),
        "unnecessary_hours": any(e.get("field") == "hours" for e in ground),
    }
    if field in ("social", "unrelated"):
        # A social sign-off needs no lookup; other out-of-scope requests may elicit clarification.
        return result | {
            "no_lookup": not lookups,
            "joint": not lookups and not heard.strip() if field == "social" else None,
        }
    ev = ground[0] if len(ground) == 1 else {}
    if field == "hours":
        spans = ev.get("field_evidence") == gold["spans"]
        expected = gold["text"]
    else:
        span = gold["spans"][field]
        spans = "evidence" in ev and ev["evidence"] == span
        expected = reply(
            ("opening", "closing").index(field), span["value"] if span else None
        )
    bound = bool(ev) and all(ev.get(k) == gold[k] for k in ("source", "version"))
    spoken = (
        abstains(audible)
        if expected == UNKNOWN
        else value_words(audible) == value_words(expected)
    )
    return result | {
        "expected": expected,
        "source_version": bound,
        "field_correct": ev.get("field") == field,
        "exact_spans": spans,
        "audible": spoken,
        "exact_words": tokens(audible) == tokens(expected),
        "joint": ev.get("field") == field and spans and bound and spoken,
    }


def run_panel(run, arm, panel, scope, grace, device):
    rows = list(inputs(panel))
    if not rows:
        raise ValueError("No confirmed recordings in this panel yet")
    if any(
        r["language"] != "en"
        or r["split"] not in ("development", "development-field-paired")
        or file_hash(p) != r["wav_sha256"]
        for r, p in rows
    ):
        raise ValueError(
            "Recording is outside the admitted English development inventory"
        )
    engine = Receptionist(
        path_for(PARENT_RUN, arm),
        BASE / "retrieval.pt",
        READER,
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    if scope == "office":
        slot = engine.slots
        engine.slots = lambda seq: controlled_slots(slot, "learned-scoped", seq)
    dest = run / panel / arm / f"{scope}-grace{grace}"
    scans = dest / "asr-input"
    scans.mkdir(exist_ok=True, parents=True)
    transcribe = load_transcriber(WORK.parent / "whisper-small.en", device)
    prov = {
        "weights": engine.checkpoints,
        "scope": scope,
        "grace": grace,
        "script": file_hash(Path(__file__)),
        "generator": file_hash(Path(__file__).with_name("binding_human.py")),
        "asr": file_hash(WORK.parent / "whisper-small.en/model.safetensors"),
    }
    marker = dest / "provenance.json"
    if marker.exists() and prov != read(marker):
        raise ValueError("Changed replay inputs; use a new run")
    write_json(marker, prov)
    cache = {}
    counts = {}
    details = []
    for r, path in rows:
        rec = dest / (r["id"] + ".json")
        if rec.exists():
            trial = read(rec)
        else:
            trial = {
                "id": r["id"],
                "input": file_hash(path),
                "input_asr": transcribe(path),
                "editions": [],
            }
            for name, pack, gold in editions(r["episode"], r["site"]):
                pcm, events = replay(engine, pack, read_pcm(path), grace)
                wav = dest / (r["id"] + "-" + name + ".wav")
                write_wav(wav, pcm)
                heard = score_signal(pcm, transcribe, cache, scans)
                trial["editions"].append(
                    {
                        "name": name,
                        "heard": heard,
                        "gold": gold,
                        "events": events,
                        "wav": wav.name,
                        "sha256": file_hash(wav),
                    }
                )
            pending = rec.with_suffix(".partial")
            write_json(pending, trial)
            pending.replace(rec)
        if trial["input"] != r["wav_sha256"] or len(trial["editions"]) != 5:
            raise ValueError("Wrong trial")
        scores = []
        for (name, _, gold), t in zip(
            editions(r["episode"], r["site"]), trial["editions"], strict=True
        ):
            if (t["name"], t["gold"], file_hash(dest / t["wav"])) != (
                name,
                gold,
                t["sha256"],
            ):
                raise ValueError("Changed trial")
            scores.append(
                outcome(
                    r["field"], gold, t["heard"], t["events"], r.get("question_end_s")
                )
            )
        groups = [r.get("cohort", r["field"])]
        if panel == "telephone" and r.get("cohort") == "introduced" and r["primary"]:
            groups.append("introduced-primary")
        for group in groups:
            c = counts.setdefault(group, Counter())
            c.update(
                recordings=1,
                current_spoke_value=scores[0]["spoke_value"],
                current_hours=scores[0]["unnecessary_hours"],
                current_looked_up=bool(scores[0]["lookups_s"]),
                empty_abstained=scores[-1]["abstained"],
            )
            if scores[0]["joint"] is not None:
                all_edits = all(t["joint"] for t in scores)
                c.update(
                    all_editions=all_edits,
                    all_one_lookup=all_edits
                    and all(len(t["lookups_s"]) == 1 for t in scores),
                )
                if "question_end_s" in r:
                    c.update(
                        all_timely=all_edits and all(t["one_after_end"] for t in scores)
                    )
        details.append(
            {
                "id": r["id"],
                "field": r["field"],
                "input": r["wav_sha256"],
                "record": file_hash(rec),
            }
        )
    report = {"provenance": prov, "counts": counts, "cases": details}
    # Locally collected caller identifiers and recordings stay with the study run.
    output = (
        dest / "result.json"
        if panel == "local"
        else ROOT / f"results/recorded-fields-{panel}-{arm}-{scope}-grace{grace}.json"
    )
    write_json(output, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("panel", choices=("dstc11", "local", "synthetic", "telephone"))
    cli.add_argument("arm", choices=("lexical", "original", "wording"))
    cli.add_argument("--scope", choices=("office", "native"), default="office")
    cli.add_argument("--grace", type=int, choices=(2, 8), default=2)
    cli.add_argument("--device", default="cuda")
    a = cli.parse_args()
    a.run.mkdir(exist_ok=True, parents=True)
    with (a.run / f"{a.arm}-{a.panel}-{a.scope}-{a.grace}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_panel(a.run, a.arm, a.panel, a.scope, a.grace, a.device)
