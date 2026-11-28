"""Cross the same silence duration with a within-question pause and two full requests."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.phase_b.b2_duplex.code.listener import RMS_GATE
from src.admission import file_hash
from src.codec import FRAME

from .corpus import DAYS, ROOT, WORK, write_json
from .listener_review import read
from .reasoning_data import BASE
from .retrieval import catalogue
from .session import Receptionist, Session
from .spotter_score import weights
from .turn_completion import CompletionGate
from .voice import read_pcm
from .weekday_speakers import SPLITS


def frames(split, row):
    path = WORK / "callers" / split / row["wav"]
    if file_hash(path) != row["sha256"]:
        raise ValueError("Changed source recording")
    pcm = read_pcm(path)
    x = np.pad(pcm, (0, -len(pcm) % FRAME)).reshape(-1, FRAME)
    voiced = np.flatnonzero(
        np.sqrt((x.astype(np.float64) ** 2).mean(1)) / 32768 >= RMS_GATE
    )
    return x, voiced


def controls():
    split = SPLITS["position"]
    rows = read(WORK / "callers" / split / "manifest.json")
    for voice in ("af_sarah", "am_adam"):
        # Prefer the office Friday request, then other weekdays, using only the
        # location and number of pauses to choose a source recording.
        choices = sorted(
            (
                r
                for r in rows
                if r["speaker"] == voice and r["site"] == 0 and r["family"] == 1
            ),
            key=lambda r: -r["day"],
        )
        for r in choices:
            x, active = frames(split, r)
            parts = np.split(active, np.flatnonzero(np.diff(active) > 4) + 1)
            if len(parts) == 2:
                left = x[active[0] : parts[0][-1] + 1]
                right = x[parts[1][0] : active[-1] + 1]
                yield "within", voice, left, right, [DAYS[r["day"]]], [r["sha256"]]
                break
        else:
            raise ValueError("Expected a naturally divided office question")
    for voice in ("af_sarah", "am_adam"):
        questions = [
            next(
                r
                for r in rows
                if (r["site"], r["family"], r["day"], r["speaker"])
                == (0, 2, day, voice)
            )
            for day in (0, 4)
        ]
        tracks = []
        for r in questions:
            x, active = frames(split, r)
            if (np.diff(active) > 4).any():
                raise ValueError(
                    "Control requires two individually continuous requests"
                )
            tracks.append(x[active[0] : active[-1] + 1])
        yield (
            "between",
            voice,
            *tracks,
            ["Monday", "Friday"],
            [r["sha256"] for r in questions],
        )


def check(run, device, *, completion_study=False):
    listener = weights(run, "parent" if completion_study else "utterance")
    engine = Receptionist(
        listener,
        BASE / "retrieval.pt",
        BASE / "reader.pt",
        device=device,
        reader_query="top1",
        assets=BASE,
    )
    pack = catalogue("development", 0, 1)[0]
    policies = [("0", 0, None), ("2", 2, None)]
    if completion_study:
        policies.extend(
            (
                name,
                0,
                CompletionGate.load(run / name / "completion.pt", listener, device),
            )
            for name in ("acoustic", "duration")
        )
    trials = []
    totals = defaultdict(Counter)
    for boundary, voice, left, right, expected, sources in controls():
        for gap in (3, 4, 5, 6, 8):
            quiet = np.zeros((12, FRAME), dtype="<i2")
            stream = np.concatenate((quiet[:2], left, quiet[:gap], right, quiet))
            for name, grace, gate in policies:
                engine.completion = gate
                scene = Session(engine, pack, endpoint_grace_ticks=grace)
                heard = []
                try:

                    def lookup(seq, scene=scene, heard=heard):
                        text, trace = engine.ground(pack, engine.slots(seq), scene.tick)
                        heard.append(
                            {
                                "tick": scene.tick,
                                "day": trace["day"],
                                "site": trace["site"],
                                "field": trace["field"],
                                "reply": text,
                            }
                        )
                        return []

                    scene.decide = lookup
                    for frame in stream:
                        scene.step(frame)
                finally:
                    scene.close()
                days = [h["day"] for h in heard]
                m = totals[f"{boundary}-{name}"]
                m["trials"] += 1
                m["correct_turn_count"] += len(days) == len(expected)
                m["correct_weekday_sequence"] += days == expected
                trials.append(
                    {
                        "within_or_between": boundary,
                        "caller": voice,
                        "gap_ticks": gap,
                        "grace_ticks": grace,
                        **({"policy": name} if completion_study else {}),
                        "expected_days": expected,
                        "observed": heard,
                        "inputs": sources,
                    }
                )
    write_json(
        ROOT
        / "results"
        / (
            "turn-completion-pause-control.json"
            if completion_study
            else "weekday-pause-control.json"
        ),
        {"listener": file_hash(listener), "scores": dict(totals), "trials": trials},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--completion-study", action="store_true")
    a = p.parse_args()
    check(a.run, a.device, completion_study=a.completion_study)
