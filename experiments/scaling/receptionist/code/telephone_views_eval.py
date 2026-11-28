"""Intervene on the requested fields and follow each recorded request through handbook edits to speech."""

import argparse
import asyncio
import fcntl
from collections import Counter
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .corpus import ROOT, WORK, write_json
from .hours_review import controlled_slots, replay, score_signal
from .listener_review import read
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN, READER, editions, inputs, outcome
from .schedule_voice_calls import roster
from .session import Receptionist
from .telephone_browser import replay_editions
from .telephone_eval import score
from .telephone_views_fit import ARMS
from .voice import read_pcm

BASELINE = ROOT / "results/schedule-voice-calls-parent.json"
OLD_CALLS = Path("runs/receptionist-schedule-voice-01/calls/parent")


def weight(run, arm):
    if arm == "field-oracle":
        path = PARENT_RUN / "lexical/listener.pt"
        digest = read(BASELINE)["provenance"]["weights"]["listener"]
    else:
        path = run / arm / "listener.pt"
        digest = read(ROOT / f"results/telephone-views-fit-{arm}.json")["listener"]
    if file_hash(path) != digest:
        raise ValueError("Wrong listener")
    return path


def controls(run, arm):
    prior = read(ROOT / "results/telephone-listener-lexical.json")
    for name, key in (
        ("caller-controls.pt", "control_bank"),
        ("development-states.pt", "synthetic_bank"),
    ):
        source = PARENT_RUN / name
        target = run / name
        if file_hash(source) != prior[key]:
            raise ValueError("Changed evaluation controls")
        if not target.exists():
            try:
                target.symlink_to(source.resolve())
            except FileExistsError:
                pass
        if file_hash(target) != prior[key]:
            raise ValueError("Incorrect control bank in run directory")
    score(run, arm)


def panels(oracle):
    baseline = {r["id"]: r for r in read(BASELINE)["callers"]}
    for i, (r, p) in enumerate(roster()):
        ref = baseline[r["id"]]
        prefix = OLD_CALLS / (r["id"] + ".json")
        if file_hash(prefix) != ref["record"] or r["wav_sha256"] != ref["input"]:
            raise ValueError("Different baseline trace or caller")
        cases = list(editions(53000 + 37 * i, 0))
        archive = read(prefix)
        if [(k, g) for k, _, g in cases] != [
            (t["edition"], t["gold"]) for t in archive
        ]:
            raise ValueError("Different handbook conditions")
        yield "telephone", r, p, cases, archive
    if not oracle:
        for r, p in inputs("dstc11"):
            cases = list(editions(r["episode"], 0))
            yield "dstc11", r, p, cases if r["field"] == "hours" else cases[:1], None


def calls(run, arm, device):
    dest = run / "calls" / arm
    asr_dir = dest / "asr"
    asr_dir.mkdir(parents=True, exist_ok=True)
    engine = Receptionist(
        weight(run, arm),
        BASE / "retrieval.pt",
        READER,
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    native = engine.slots
    mode = "always-scoped" if arm == "field-oracle" else "learned-scoped"
    engine.slots = lambda seq: controlled_slots(native, mode, seq)
    ref = read(BASELINE)["provenance"]
    actual = engine.checkpoints
    if any(actual[k] != ref["weights"][k] for k in ("reader", "retrieval", "voice")):
        raise ValueError("The downstream system changed")
    prov = {
        "weights": actual,
        "mimi": file_hash(BASE / "mimi.safetensors"),
        "mode": mode,
        "code": file_hash(Path(__file__)),
        "baseline": file_hash(BASELINE),
        "grace_ticks": 2,
        "session": file_hash(ROOT / "code/session.py"),
        "editions": file_hash(ROOT / "code/recorded_fields.py"),
    }
    if (prov["session"], prov["editions"]) != (ref["session"], ref["editions"]):
        raise ValueError("Session or handbook generator differs from the baseline")
    marker = dest / "conditions.json"
    if marker.exists() and read(marker) != prov:
        raise ValueError("Replay conditions changed")
    write_json(marker, prov)
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    cache, records = {}, []
    for cohort, row, path, cases, archive in panels(arm == "field-oracle"):
        identifier = row["id"]
        if file_hash(path) != row["wav_sha256"] or row["language"] != "en":
            raise ValueError("Invalid caller input")
        folder = dest / cohort / identifier
        folder.mkdir(parents=True, exist_ok=True)
        traces = folder / "editions.json"
        if not traces.exists():
            detail = []
            for i, (name, pack, gold) in enumerate(cases):
                pcm, events = replay(engine, pack, read_pcm(path), 2)
                wav = folder / f"{i}.wav"
                write_wav(wav, pcm)
                heard = score_signal(pcm, asr, cache, asr_dir)
                detail.append(
                    {
                        "edition": name,
                        "gold": gold,
                        "heard": heard,
                        "events": events,
                        "input": row["wav_sha256"],
                        "output": file_hash(wav),
                        "wav": wav.name,
                    }
                )
            stage = traces.with_suffix(".partial")
            write_json(stage, detail)
            stage.replace(traces)
        metrics = {}
        for tr, (name, _, gold) in zip(read(traces), cases, strict=True):
            if (tr["edition"], tr["gold"], tr["input"], tr["output"]) != (
                name,
                gold,
                row["wav_sha256"],
                file_hash(folder / tr["wav"]),
            ):
                raise ValueError("Different saved trial")
            metrics[name] = outcome(
                row["field"], gold, tr["heard"], tr["events"], row.get("question_end_s")
            )
        record = {
            "id": identifier,
            "panel": cohort,
            "field": row["field"],
            "cohort": row.get("cohort"),
            "input": row["wav_sha256"],
            "trace": file_hash(traces),
            "scores": metrics,
        }
        if archive:
            record["baseline"] = {
                t["edition"]: outcome(
                    row["field"],
                    t["gold"],
                    t["heard"],
                    t["events"],
                    row["question_end_s"],
                )
                for t in archive
            }
        records.append(record)
    write_json(
        ROOT / f"results/telephone-views-calls-{arm}.json",
        {"provenance": prov, "scores": totals(records), "callers": records},
    )


def totals(records):
    counts = Counter()
    for r in records:
        scores = r["scores"]
        if r["panel"] == "dstc11":
            if r["field"] == "unrelated":
                counts["unrelated_withheld"] += scores["current"]["no_lookup"]
                counts["unrelated_answered_as_hours"] += scores["current"][
                    "unnecessary_hours"
                ]
                counts["unrelated"] += 1
            else:
                counts["external_all_five"] += all(m["joint"] for m in scores.values())
                counts["external_hours"] += 1
            continue
        old = r["baseline"]
        old_pass = all(m["joint"] for m in old.values())
        passed = all(m["joint"] for m in scores.values())
        counts.update(
            callers=1,
            all_five=passed,
            gained=passed and not old_pass,
            lost=old_pass and not passed,
            one_timely_all=passed and all(m["one_after_end"] for m in scores.values()),
            both_field_all=all(m["field_correct"] for m in scores.values()),
            source_revision_all=all(m["source_version"] for m in scores.values()),
            spans_all=all(m["exact_spans"] for m in scores.values()),
            empty_abstain=scores["empty"]["abstained"],
            both_withdrawn_abstain=all(
                scores[k]["abstained"]
                for k in ("opening-withdrawn", "closing-withdrawn")
            ),
        )
    return counts


async def browser(run, arm, device):
    # One previous miss and one previous success, chosen using only the frozen baseline.
    old = {r["id"]: r for r in read(BASELINE)["callers"]}
    callers = [(i, r) for i, (r, _) in enumerate(roster()) if r["cohort"] == "short"]
    reports = {}
    for label, want in (("prior-miss", False), ("prior-pass", True)):
        i, row = next(
            (i, r)
            for i, r in callers
            if (len(old[r["id"]]["passed_editions"]) == 5) == want
        )
        reports[label] = await replay_editions(
            run,
            arm,
            device,
            [row],
            list(editions(53000 + 37 * i, 0)),
            BASE / "voice.pt",
            run / "paced" / arm / label,
        )
    write_json(ROOT / f"results/telephone-views-browser-{arm}.json", reports)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=(*ARMS, "field-oracle"))
    p.add_argument("part", choices=("calls", "controls", "browser"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.arm == "field-oracle" and a.part != "calls":
        p.error("Oracle applies only to the labelled hours intervention")
    with (a.run / f"{a.arm}-{a.part}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        weight(a.run, a.arm)
        if a.part == "calls":
            calls(a.run, a.arm, a.device)
        elif a.part == "controls":
            controls(a.run, a.arm)
        else:
            asyncio.run(browser(a.run, a.arm, a.device))
