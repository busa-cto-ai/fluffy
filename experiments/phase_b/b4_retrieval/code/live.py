"""Build paced microphone trials and score audio rendered by the browser."""

import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from experiments.phase_b.b3_evidence.code.evaluate import (
    sound,
    transcript_fact,
)
from src.admission import file_hash
from src.codec import FRAME, RATE

from .evaluate import DIRECT, QUESTIONS, REPLAY_INPUTS, checks


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    panel = []
    for name, profile, turns in [
        ("matched", "standard", ["hours"]),
        ("shuffled", "reversed", ["hours"]),
        ("changed-fact", "alternate", ["hours"]),
        ("archive", "archive-only", ["hours"]),
        ("no-lookup", "standard", ["direct"]),
        ("followup", "standard", ["badge", "repeat"]),
        ("barge", "reversed", ["hours", "badge"]),
    ]:
        pieces = [np.zeros(round(1.6 * RATE), dtype="<i2")]
        offsets = []
        hashes = []
        for i, topic in enumerate(turns):
            path = (
                DIRECT
                if topic == "direct"
                else REPLAY_INPUTS / "b3-awb-repeat-0.wav"
                if topic == "repeat"
                else QUESTIONS[topic][0]
            )
            x = sound(path).flatten()
            active = np.flatnonzero(abs(x.astype(np.int32)) > 128)
            x = x[max(0, active[0] - 480) : active[-1] + 481]
            start = sum(map(len, pieces))
            offsets.append([start, start + len(x)])
            hashes.append(hashlib.sha256(x.tobytes()).hexdigest())
            gap = 1.55 if name == "barge" and i == 0 else 4.5
            pieces.extend([x, np.zeros(round(RATE * gap), dtype="<i2")])
        pcm = np.concatenate(pieces)
        write_wav(out / (name + ".wav"), pcm)
        panel.append(
            {
                "name": name,
                "profile": profile,
                "turns": turns,
                "question_ranges": offsets,
                "question_sha256": hashes,
                "frames": (len(pcm) + FRAME - 1) // FRAME,
            }
        )
    (out / "panel.json").write_text(json.dumps(panel, indent=2) + "\n")


def score(panel, traces, out):
    out.mkdir(parents=True, exist_ok=False)
    transcribe = load_transcriber(Path("work/whisper-small.en"), "cpu")
    rows = []
    for case in json.loads((panel / "panel.json").read_text()):
        handle = json.loads((panel / (case["name"] + ".json")).read_text())
        root = traces / handle["session"]
        trace = json.loads((root / "trace.json").read_text())
        summary = trace["summary"]
        with wave.open(str(root / "playout.wav")) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").reshape(
                -1, FRAME
            )
        frames = trace["frames"]
        events = trace["events"]
        starts = [i for i, e in enumerate(events) if e["kind"] == "onset"]
        starts.append(len(events))
        cuts = summary["corrections"]
        ok = {
            "capture": len(frames) == len(pcm) == summary["frames"] >= case["frames"]
            and summary["capture_contiguous"]
            and summary["missing_mic_samples"] == 0,
            "input": handle["captured_question_sha256"] == case["question_sha256"],
            "playout": summary["late_packets"] == summary["playout_misses"] == 0,
            "stopped": summary["stopped_by_client"],
            "turns": len(starts) - 1 == len(case["turns"]),
            "catalog": [e["profile"] for e in events if e["kind"] == "handbook"]
            == [case["profile"]],
            "interruption": len(cuts) == int(case["name"] == "barge")
            and all(c["audible_overlap"] and 0 <= c["stop_ms"] <= 160 for c in cuts),
        }
        turns = []
        for i, topic in enumerate(case["turns"][: len(starts) - 1]):
            segment = events[starts[i] : starts[i + 1]]
            query = source = None
            fact = "red"
            version = 1
            if topic != "direct":
                _, query, source, _, fact, alternate = QUESTIONS[
                    "badge" if topic == "repeat" else topic
                ]
                if case["profile"] == "alternate":
                    fact = alternate
                    version = 2
                if case["profile"] == "archive-only":
                    source = None
                    fact = "unknown"
            replies = [e for e in segment if e["kind"] in ("reply", "grounded")]
            heard = ""
            audible = False
            if len(replies) == 1:
                epoch = replies[0]["epoch"]
                slots = [j for j, f in enumerate(frames) if f["played_epoch"] == epoch]
                audio = pcm[slots].flatten()
                active = np.flatnonzero(abs(audio.astype(np.int32)) > 128)
                if len(active):
                    audible = True
                    path = out / f"{case['name']}-{i}.wav"
                    write_wav(path, np.pad(audio[: active[-1] + 1], (0, RATE // 2)))
                    heard = transcribe(path)
            tests = checks(
                segment, query, source, fact, transcript_fact(heard), version
            )
            if case["name"] == "barge" and i == 0:
                # First answer is deliberately cut mid-sentence.
                del tests["spoken"]
                tests["interrupted_answer"] = (
                    audible and len(replies) == 1 and replies[0]["label"] == fact
                )
            ok[f"turn_{i}"] = all(tests.values())
            turns.append(
                {
                    "topic": topic,
                    "transcript": heard,
                    "checks": tests,
                    "events": segment,
                }
            )
        rows.append(
            {
                "case": case["name"],
                "profile": case["profile"],
                "checks": ok,
                "turns": turns,
                "summary": summary,
                "input_sha256": handle["captured_question_sha256"],
                "playout_sha256": file_hash(root / "playout.wav"),
            }
        )
        print(case["name"], ok, [t["transcript"] for t in turns], flush=True)
    (out / "report.json").write_text(json.dumps(rows, indent=2) + "\n")
    return all(all(r["checks"].values()) for r in rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["build", "score"])
    p.add_argument("panel", type=Path)
    p.add_argument("--traces", type=Path, default=Path("runs/b4-live"))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.mode == "build":
        build(a.panel)
    else:
        raise SystemExit(0 if score(a.panel, a.traces, a.out) else 1)
