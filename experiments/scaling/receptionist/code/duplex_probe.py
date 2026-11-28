"""Replay an English development correction on the real browser clock and score its playout."""

import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash
from src.codec import FRAME, RATE

from .corpus import WORK, write_json
from .measure import tokens
from .passage_context import live_context_profiles
from .retrieval import catalogue
from .voice import read_pcm
from .voice_text import UNKNOWN, reply


def prepare(dest, revisions=False, *, passage_context=False):
    dest.mkdir(parents=True, exist_ok=False)
    folder = WORK / "callers/development"
    rows = json.loads((folder / "manifest.json").read_text())
    cases = [(0, 0), (1, 2)]
    tracks = []
    for day, field in cases:
        row = next(
            r
            for r in rows
            if (r["site"], r["family"], r["day"], r["field"]) == (0, 0, day, field)
        )
        path = folder / row["wav"]
        if file_hash(path) != row["sha256"]:
            raise ValueError("Caller recording differs from manifest")
        x = read_pcm(path)
        voiced = np.flatnonzero(np.abs(x.astype(np.int32)) > 128)
        tracks.append(x[voiced[0] - 120 : voiced[-1] + 121])
    start = RATE // 2
    if revisions or passage_context:
        # Complete all three turns on one worklet clock and WebSocket. Each corpus
        # change lands in silence after the prior answer and before the next question.
        track = tracks[0]
        stride = len(track) + RATE * 6
        ranges = [
            (start + i * stride, start + i * stride + len(track)) for i in range(3)
        ]
        sound = np.zeros(ranges[-1][1] + 6 * RATE, dtype="<i2")
        for a, b in ranges:
            sound[a:b] = track
        name = (
            "same-question-history-restored"
            if passage_context
            else "same-question-revised-empty"
        )
        write_wav(dest / (name + ".wav"), sound)
        if passage_context:
            scenes = live_context_profiles()
            profiles = list(scenes)
            keys = [gold for _, gold in scenes.values()]
            answers = [
                reply(0, k["evidence"]["value"] if k["evidence"] else None)
                for k in keys
            ]
            sources = [k["source"] for k in keys]
            versions = [k["version"] for k in keys]
        else:
            profiles = ["current", "revised", "empty"]
            answers, sources = [], []
            for revision in (1, 2):
                _, gold = catalogue("development", 0, revision)
                source, values = gold[0]
                sources.append(source)
                answers.append(reply(0, values[0, 0]["value"]))
            if sources[0] != sources[1] or answers[0] == answers[1]:
                raise ValueError("Expected a changed fact from a stable source")
            answers.append(UNKNOWN)
            sources.append(None)
            versions = [1, 2, None]
        write_json(
            dest / "panel.json",
            [
                {
                    "name": name,
                    "profile": profiles[0],
                    "frames": int(np.ceil(len(sound) / FRAME)),
                    "question_ranges": ranges,
                    "question_sha256": hashlib.sha256(track.tobytes()).hexdigest(),
                    "handbook_changes": [
                        {"capture_frame": start_tick // FRAME - 6, "profile": profile}
                        for (start_tick, _), profile in zip(
                            ranges[1:], profiles[1:], strict=True
                        )
                    ],
                    "expected": answers,
                    "sources": sources,
                    "versions": versions,
                }
            ],
        )
        return
    onset = start + len(tracks[0]) + int(1.45 * RATE)
    sound = np.zeros(onset + len(tracks[1]) + 6 * RATE, dtype="<i2")
    ranges = [(start, start + len(tracks[0])), (onset, onset + len(tracks[1]))]
    for x, (a, b) in zip(tracks, ranges, strict=True):
        sound[a:b] = x
    name = "office-correction"
    write_wav(dest / (name + ".wav"), sound)
    _, gold = catalogue("development", 0, 1)
    expected = [reply(field, gold[0][1][day, field]["value"]) for day, field in cases]
    write_json(
        dest / "panel.json",
        [
            {
                "name": name,
                "profile": "current",
                "frames": int(np.ceil(len(sound) / FRAME)),
                "question_ranges": ranges,
                "expected": expected,
            }
        ],
    )


def score(dest, traces, device):
    (trial,) = json.loads((dest / "panel.json").read_text())
    browser = json.loads((dest / (trial["name"] + ".json")).read_text())
    folder = traces / browser["session"]
    logged = json.loads((folder / "trace.json").read_text())
    events = [e for e in logged["events"] if e["kind"] == "grounded"]
    with wave.open(str(folder / "playout.wav")) as f:
        sound = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
    segments = []
    asr = load_transcriber(Path("work/whisper-small.en"), device)
    for e in events:
        frames = [
            r["tick"]
            for r in logged["frames"]
            if r["played_epoch"] == e["epoch"] and r["first"] is not None
        ]
        if not frames:
            continue
        pcm = sound[frames[0] * FRAME : (frames[-1] + 1) * FRAME]
        path = dest / f"played-epoch-{e['epoch']}.wav"
        write_wav(path, np.pad(pcm, (2400, 12000)))
        segments.append(
            {
                "planned": e["label"],
                "heard": asr(path),
                "source": e.get("source"),
                "version": e.get("version"),
                "first_tick": frames[0],
                "last_tick": frames[-1],
            }
        )
    correct = len(segments) == 2 and tokens(segments[-1]["heard"]) == tokens(
        trial["expected"][-1]
    )
    result = {
        "development": True,
        "browser": browser,
        "expected": trial["expected"],
        "played": segments,
    }
    if "handbook_changes" in trial:
        handbooks = [e for e in logged["events"] if e["kind"] == "handbook"]
        profiles = [
            trial["profile"],
            *(c["profile"] for c in trial["handbook_changes"]),
        ]
        count = len(profiles)
        if any(
            len(trial[key]) != count
            for key in ("question_ranges", "sources", "versions", "expected")
        ):
            raise ValueError(
                "Each handbook revision requires its own question and target"
            )
        same_capture = (
            browser["captured_question_sha256"] == [trial["question_sha256"]] * count
        )
        aligned = len(handbooks) == len(events) == len(segments) == count and all(
            change["profile"] == profile
            and change["tick"] <= start // FRAME < answer["tick"]
            and answer["tick"]
            < (handbooks[i + 1]["tick"] if i + 1 < count else browser["frames"] + 1)
            for i, (change, profile, (start, _), answer) in enumerate(
                zip(handbooks, profiles, trial["question_ranges"], events)
            )
        )
        result.update(
            handbook_events=handbooks,
            identical_questions_captured=same_capture,
            changes_applied_before_questions=aligned,
            correct_all_turns=same_capture
            and aligned
            and all(
                s["source"] == source
                and s["version"] == version
                and tokens(s["heard"]) == tokens(expected)
                for s, source, version, expected in zip(
                    segments,
                    trial["sources"],
                    trial["versions"],
                    trial["expected"],
                    strict=True,
                )
            ),
        )
        if count == 3:
            result["correct_three_turns"] = result["correct_all_turns"]
    else:
        result["correct_complete_replacement"] = correct
    write_json(dest / "score.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "score"))
    p.add_argument("dest", type=Path)
    p.add_argument("--traces", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--passage-context",
        action="store_true",
        help="Replay the long handbook, history only, and restored current rules",
    )
    p.add_argument(
        "--revisions",
        action="store_true",
        help="Prepare three identical questions on one session with a revised and then empty handbook.",
    )
    a = p.parse_args()
    if a.command == "prepare":
        prepare(a.dest, a.revisions, passage_context=a.passage_context)
    else:
        score(a.dest, a.traces, a.device)
