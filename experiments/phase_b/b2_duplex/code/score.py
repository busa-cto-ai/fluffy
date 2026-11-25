"""Score the AudioWorklet's rendered samples on the reserved full-duplex panel."""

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


def score(panel, traces, out, weights, device):
    out.mkdir(parents=True, exist_ok=False)
    asr = load_transcriber(weights, device)
    cases = []
    for spec in json.loads((panel / "panel.json").read_text()):
        name = spec["name"]
        handle = json.loads((panel / f"{name}.json").read_text())
        root = traces / handle["summary"]["session"]
        trace = json.loads((root / "trace.json").read_text())
        summary = trace["summary"]
        frames = trace["frames"]
        events = trace["events"]
        with wave.open(str(root / "playout.wav")) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").reshape(
                -1, FRAME
            )
        assert len(pcm) == len(frames) == summary["frames"]
        decisions = [e["label"] for e in events if e["kind"] == "decision"]
        replies = [e for e in events if e["kind"] == "reply"]
        checks = {
            "decisions": decisions == spec["labels"],
            "replies": [r["label"] for r in replies]
            == [x for x in spec["labels"] if x != "other"],
            "capture": summary["capture_contiguous"]
            and summary["missing_mic_samples"] == 0,
            "deadlines": summary["playout_misses"] == summary["late_packets"] == 0,
            "clean_stop": summary["stopped_by_client"] and not handle["errors"],
        }
        cuts = summary["corrections"]
        checks["interruption"] = len(cuts) == int(len(spec["labels"]) == 2) and all(
            c.get("audible_overlap") and 0 <= c["stop_ms"] <= 160 for c in cuts
        )
        heard = ""
        expected = spec["labels"][-1] if spec["labels"] else "other"
        decision_ticks = [
            event["tick"] for event in events if event["kind"] == "decision"
        ]
        if replies and decision_ticks and replies[-1]["tick"] == decision_ticks[-1]:
            epoch = replies[-1]["epoch"]
            audio = pcm[[f["played_epoch"] == epoch for f in frames]].flatten()
            idx = np.flatnonzero(np.abs(audio.astype(np.int32)) > AUDIBLE)
            if idx.size:
                path = out / (name + ".wav")
                write_wav(path, np.pad(audio[: idx[-1] + 1], (0, RATE // 2)))
                heard = asr(path)
        if expected != "other":
            checks["spoken_answer"] = (
                normalize(heard) == f"please find the {expected} light"
            )
        elif cuts:
            # Every slot after the interrupted epoch has to remain silent.
            later = pcm[
                [
                    f["tick"] * FRAME > cuts[-1].get("last_audible_sample", -1)
                    for f in frames
                ]
            ]
            checks["spoken_answer"] = not (
                np.abs(later.astype(np.int32)) > AUDIBLE
            ).any()
        else:
            checks["spoken_answer"] = not (np.abs(pcm.astype(np.int32)) > AUDIBLE).any()
        cases.append(
            {
                "case": name,
                "checks": checks,
                "decisions": decisions,
                "final_transcript": heard,
                "playout_sha256": file_hash(root / "playout.wav"),
                "summary": summary,
            }
        )
    report = {"passed": all(all(c["checks"].values()) for c in cases), "cases": cases}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print([(c["case"], c["final_transcript"], c["checks"]) for c in cases], flush=True)
    return report["passed"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("traces", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--whisper", type=Path, default=Path("work/whisper-small.en"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    raise SystemExit(0 if score(a.panel, a.traces, a.out, a.whisper, a.device) else 1)
