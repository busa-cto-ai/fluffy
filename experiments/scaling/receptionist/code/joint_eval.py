"""Trace clock-pair predictions through single-field speech, real callers and browser playout."""

import argparse
import asyncio
import fcntl
from collections import Counter
from itertools import chain
from pathlib import Path

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .corpus import ROOT, WORK, write_json
from .hours_review import controlled_slots, replay, score_signal
from .joint_bank import RESERVE, RESERVE_SHA
from .listener_review import read
from .range_calls import evaluate
from .range_panels import source_rows
from .range_reader import CLOCK, clock_value
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN, outcome
from .schedule_voice_calls import roster
from .service_eval import browser, role_cases, spoken_panel, written
from .service_report import audit
from .session import Receptionist
from .telephone_eval import path_for
from .voice import read_pcm

STUDY = "joint-hours"
ARMS = (
    "pointer",
    "independent-37",
    "joint-37",
    "limited-37",
    "independent-83",
    "joint-83",
    "limited-83",
)


def reserved():
    if file_hash(RESERVE) != RESERVE_SHA:
        raise ValueError("Reserved source snapshot changed")
    for idx, r in enumerate(read(RESERVE)["sources"], 1100):
        if [clock_value(m.group()) for m in CLOCK.finditer(r["body"])] != r["clocks"]:
            raise ValueError("Unexpected source clock sequence")
        yield from source_rows(r, idx, "reserved", r["body"], r["queries"], 901)


def calls():
    yield from chain(reserved(), spoken_panel())


def human(run, arm, device, native):
    engine = Receptionist(
        path_for(PARENT_RUN, "lexical"),
        BASE / "retrieval.pt",
        run / arm / "reader.pt",
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    mode = "native" if native else "office-supplied"
    if not native:
        original = engine.slots
        engine.slots = lambda seq: controlled_slots(original, "learned-scoped", seq)
    dest = run / "human" / mode / arm
    asr_dir = dest / "asr"
    asr_dir.mkdir(parents=True, exist_ok=True)
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    cache, rows, per_edit, by_cohort = {}, [], {}, {}
    cases = role_cases()
    for person, path in roster():
        if person["language"] != "en" or file_hash(path) != person["wav_sha256"]:
            raise ValueError("Unexpected telephone recording")
        wins = []
        for edit, pack, gold in cases:
            pcm, events = replay(engine, pack, read_pcm(path), 2)
            wav = dest / (person["id"] + "-" + edit + ".wav")
            write_wav(wav, pcm)
            heard = score_signal(pcm, asr, cache, asr_dir)
            score = outcome("hours", gold, heard, events, person["question_end_s"])
            wins.append(score)
            per_edit.setdefault(edit, Counter()).update(
                calls=1, **{k: int(v) for k, v in score.items() if isinstance(v, bool)}
            )
            rows.append(
                {
                    "caller": person["id"],
                    "cohort": person["cohort"],
                    "input": person["wav_sha256"],
                    "edit": edit,
                    "gold": gold,
                    "events": events,
                    "heard": heard,
                    "wav": wav.name,
                    "sha256": file_hash(wav),
                    "score": score,
                }
            )
        by_cohort.setdefault(person["cohort"], Counter()).update(
            callers=1,
            all_five=all(s["joint"] for s in wins),
            both_role_edits=all(s["joint"] for s in wins[:2]),
            all_five_timely=all(s["joint"] and s["one_after_end"] for s in wins),
        )
    write_json(dest / "turns.json", rows)
    write_json(
        ROOT / f"results/{STUDY}-human-{mode}-{arm}.json",
        {
            "weights": engine.checkpoints,
            "conditions": mode,
            "distinct_callers": len({r["input"] for r in rows}),
            "editions": per_edit,
            "cohorts": by_cohort,
            "traces": file_hash(dest / "turns.json"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("task", choices=("written", "calls", "human", "browser", "audit"))
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS[:4]))
    p.add_argument("--native", action="store_true")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / "eval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.task == "written":
            written(
                a.run,
                a.device,
                arms=ARMS,
                extra_panel=reserved(),
                study=STUDY,
                manifest_sha=RESERVE_SHA,
            )
        elif a.task == "audit":
            audit(
                a.run,
                a.arms,
                study=STUDY,
                manifest_sha=RESERVE_SHA,
                separate_views=True,
            )
        else:
            for arm in a.arms:
                if a.task == "calls":
                    evaluate(
                        a.run,
                        arm,
                        a.device,
                        panel_factory=calls,
                        study=STUDY,
                        manifest=RESERVE,
                    )
                elif a.task == "human":
                    human(a.run, arm, a.device, a.native)
                else:
                    asyncio.run(browser(a.run, arm, a.device, study=STUDY))
