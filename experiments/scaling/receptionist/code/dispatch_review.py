"""Measure suppressed lookups, missed genuine questions, selected evidence and audible output."""

import argparse
import fcntl
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash
from src.codec import FRAME

from .corpus import ROOT, WORK, write_json
from .dispatch_fit import ARMS
from .hours_review import controlled_slots, score_signal
from .listener_review import read
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN, READER, editions, inputs, outcome
from .schedule_gate import ScheduleSession, enable
from .session import Receptionist
from .telephone_eval import SOCIAL, path_for
from .voice import read_pcm
from .weekday_states import load


@torch.inference_mode()
def recognition(run, arm):
    from .callers import HoursReadout

    path = run / "action" / arm / "gate.pt"
    bundle = load(path)
    previous = read(ROOT / "results/telephone-listener-lexical.json")
    bank = PARENT_RUN / "caller-controls.pt"
    if (
        file_hash(bank) != previous["control_bank"]
        or bundle["listener"] != previous["listener"]
    ):
        raise ValueError("Mismatched listener or evaluation audio")
    head = HoursReadout(192).eval()
    head.load_state_dict(bundle["model"])
    records = load(bank)["records"]
    synthetic = load(PARENT_RUN / "development-states.pt")
    if (
        file_hash(PARENT_RUN / "development-states.pt") != previous["synthetic_bank"]
        or synthetic["excluded"]
    ):
        raise ValueError("Incomplete held-out wording controls")
    for row, h in zip(synthetic["rows"], synthetic["states"], strict=True):
        records.append(
            {
                "id": row["id"],
                "group": "new-wording-" + row["channel"],
                "field": row["field"],
                "states": [h],
            }
        )
    counts = defaultdict(Counter)
    for row in records:
        flags = [
            head(h[None], torch.tensor([len(h)])).item() >= bundle["threshold"]
            for h in row["states"]
        ]
        c = counts[row["group"]]
        c.update(
            recordings=1,
            one_endpoint=len(flags) == 1,
            any_dispatch=any(flags),
            exactly_one_dispatch=sum(flags) == 1,
        )
    write_json(
        ROOT / f"results/recorded-fields-action-detection-{arm}.json",
        {"gate": file_hash(path), "threshold": bundle["threshold"], "counts": counts},
    )


@torch.inference_mode()
def render(engine, pack, pcm):
    frames = np.pad(pcm, (0, -len(pcm) % FRAME)).reshape(-1, FRAME)
    silent = np.zeros(FRAME, dtype="<i2")
    session = ScheduleSession(engine, pack, endpoint_grace_ticks=2)
    signal = []
    events = []
    try:
        for tick in range(len(frames) + 160):
            _, block, items = session.step(
                frames[tick] if tick < len(frames) else silent
            )
            signal.append(block)
            events.extend(
                e
                for e in items
                if e["kind"] in ("lookup", "lookup_skipped", "grounded", "interrupt")
            )
            if session.pending is not None:
                session.pending.result(timeout=60)
            if (
                tick >= len(frames) + 6
                and session.stream is None
                and session.pending is None
                and not session.turn
            ):
                break
        else:
            raise ValueError("Audio replay budget exhausted")
    finally:
        session.close()
    return np.concatenate(signal), events


def spoken(run, arm, panels, device):
    gate = run / "action" / arm / "gate.pt"
    engine = Receptionist(
        path_for(PARENT_RUN, "lexical"),
        BASE / "retrieval.pt",
        READER,
        BASE / "voice.pt",
        device,
        reader_query="top1",
        assets=BASE,
    )
    enable(engine, gate)
    native = engine.slots
    engine.slots = lambda seq: controlled_slots(native, "learned-scoped", seq)
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    for panel in panels:
        if panel == "social":
            examples = [
                (
                    r | {"field": "social", "site": None, "episode": 12000},
                    WORK / "human-fields/social" / (r["id"] + ".wav"),
                )
                for r in read(SOCIAL)["rows"]
            ]
        else:
            examples = list(inputs(panel))
        if not examples:
            raise ValueError("No confirmed recordings")
        dest = run / "action-spoken" / arm / panel
        scans = dest / "asr-input"
        scans.mkdir(parents=True, exist_ok=True)
        prov = {
            "weights": engine.checkpoints,
            "scoring": file_hash(Path(__file__)),
            "gate_runtime": file_hash(Path(__file__).with_name("schedule_gate.py")),
            "edition_generator": file_hash(
                Path(__file__).with_name("recorded_fields.py")
            ),
            "scope": "office",
            "grace": 2,
        }
        marker = dest / "provenance.json"
        if marker.exists() and read(marker) != prov:
            raise ValueError("Replay conditions changed")
        write_json(marker, prov)
        cache = {}
        counts = defaultdict(Counter)
        details = []
        for row, p in examples:
            if file_hash(p) != row["wav_sha256"] or row["language"] != "en":
                raise ValueError("Wrong evaluation PCM or language")
            rec = dest / (row["id"] + ".json")
            cached = rec.exists()
            trials = read(rec) if cached else []
            scores = []
            for j, (name, pack, gold) in enumerate(
                editions(row["episode"], row["site"])
            ):
                wav = dest / (row["id"] + "-" + name + ".wav")
                if not cached:
                    pcm, events = render(engine, pack, read_pcm(p))
                    write_wav(wav, pcm)
                    trials.append(
                        {
                            "edition": name,
                            "gold": gold,
                            "input": row["wav_sha256"],
                            "events": events,
                            "heard": score_signal(pcm, asr, cache, scans),
                            "wav": wav.name,
                            "output": file_hash(wav),
                            "silence": not np.any(pcm),
                        }
                    )
                t = trials[j]
                if (name, gold, row["wav_sha256"], file_hash(wav)) != (
                    t["edition"],
                    t["gold"],
                    t["input"],
                    t["output"],
                ):
                    raise ValueError("Inputs or generated output changed")
                scores.append(
                    outcome(
                        row["field"],
                        gold,
                        t["heard"],
                        t["events"],
                        row.get("question_end_s"),
                    )
                )
            if not cached:
                stage = rec.with_suffix(".partial")
                write_json(stage, trials)
                stage.replace(rec)
            groups = [row.get("cohort", row["field"])]
            if groups == ["introduced"] and row.get("primary"):
                groups.append("introduced-primary")
            for group in groups:
                c = counts[group]
                all_correct = all(s["joint"] is True for s in scores)
                c.update(
                    recordings=1,
                    current_dispatched=bool(scores[0]["lookups_s"]),
                    current_spoke_value=scores[0]["spoke_value"],
                    all_five_silent=all(r["silence"] for r in trials),
                    empty_abstained=scores[-1]["abstained"],
                )
                if row["field"] not in ("social", "unrelated"):
                    c.update(all_editions=all_correct)
                    if "question_end_s" in row:
                        c.update(
                            all_timely=all_correct
                            and all(s["one_after_end"] for s in scores)
                        )
            details.append(
                {"id": row["id"], "record": file_hash(rec), "input": row["wav_sha256"]}
            )
        path = (
            dest / "result.json"
            if panel == "local"
            else ROOT / f"results/recorded-fields-action-{arm}-{panel}.json"
        )
        write_json(path, {"provenance": prov, "counts": counts, "cases": details})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument(
        "panels",
        nargs="*",
        choices=("dstc11", "synthetic", "telephone", "social", "local"),
    )
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    with (a.run / ("action-review-" + a.arm + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        recognition(a.run, a.arm)
        if a.panels:
            spoken(a.run, a.arm, a.panels, a.device)
