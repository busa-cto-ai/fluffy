"""Score every interruption in a physical microphone session from its rendered audio."""

import argparse
import json
import wave
from pathlib import Path

import numpy as np

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber, normalize
from src.admission import file_hash
from src.codec import FRAME, RATE

from .session import AUDIBLE


def assess(root, expected, out, weights, device):
    trace = json.loads((root / "trace.json").read_text())
    summary = trace["summary"]
    with wave.open(str(root / "playout.wav")) as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").reshape(
            -1, FRAME
        )
    frames = trace["frames"]
    if len(frames) != len(pcm):
        raise ValueError("Worklet trace length differs from rendered audio")
    events = trace["events"]
    decisions = [e for e in events if e["kind"] == "decision"]
    replies = [e for e in events if e["kind"] == "reply"]
    out.mkdir(parents=True, exist_ok=False)
    asr = load_transcriber(weights, device)
    cuts = []
    for number, cut in enumerate(summary["corrections"], 1):
        old = next(r for r in replies if r["epoch"] == cut["old_epoch"])
        notice = next(
            e
            for e in events
            if e["kind"] == "interrupt" and e["old_epoch"] == cut["old_epoch"]
        )
        decision = next((e for e in decisions if e["tick"] >= notice["tick"]), {})
        replacement = next(
            (r for r in replies if r["tick"] == decision.get("tick")), None
        )
        heard = ""
        if replacement:
            speech = pcm[
                [f["played_epoch"] == replacement["epoch"] for f in frames]
            ].flatten()
            active = np.flatnonzero(abs(speech.astype(np.int32)) > AUDIBLE)
            if len(active):
                path = out / f"cut-{number}-playout.wav"
                write_wav(path, np.pad(speech[: active[-1] + 1], (0, RATE // 2)))
                heard = asr(path)
        cuts.append(
            {
                **cut,
                "previous_label": old["label"],
                "next_decision": decision.get("label"),
                "replacement_transcript": heard,
                "matches_requested_trial": old["label"] == expected[0]
                and decision.get("label") == expected[1]
                and normalize(heard) == f"please find the {expected[1]} light"
                and cut.get("audible_overlap", False)
                and 0 <= cut["stop_ms"] <= 160,
            }
        )
    checks = {
        "capture": summary["capture_contiguous"]
        and summary["missing_mic_samples"] == 0,
        "playout": summary["playout_misses"] == summary["late_packets"] == 0,
        "requested_correction_demonstrated": any(
            c["matches_requested_trial"] for c in cuts
        ),
        "saved": summary["stopped_by_client"],
    }
    result = {
        "summary": summary,
        "requested_transition": expected,
        "decisions": decisions,
        "checks": checks,
        "interruptions": cuts,
        "playout_sha256": file_hash(root / "playout.wav"),
    }
    (out / "operator.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(checks),
        [
            (c["previous_label"], c["next_decision"], c["replacement_transcript"])
            for c in cuts
        ],
    )
    return all(checks.values())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path, help="Saved runs/b2-live session directory")
    p.add_argument("out", type=Path)
    p.add_argument(
        "--expected", nargs=2, choices=["red", "blue"], default=["red", "blue"]
    )
    p.add_argument("--whisper", type=Path, default=Path("work/whisper-small.en"))
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    raise SystemExit(
        0 if assess(a.session, a.expected, a.out, a.whisper, a.device) else 1
    )
