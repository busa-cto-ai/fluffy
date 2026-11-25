"""Compose a continuous microphone fixture and score the actual browser-rendered epochs."""

import argparse
import json
import wave
from pathlib import Path

import numpy as np

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.codec import FRAME, RATE

from .evaluate import GENERATED, ORIGINAL, sound, transcript_fact


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    original = sound(ORIGINAL / "friday.wav").flatten()
    badge = sound(ORIGINAL / "pickup.wav").flatten()
    follow = sound(GENERATED / "b3-awb-repeat-0.wav").flatten()

    def trimmed(x):
        live = np.flatnonzero(abs(x.astype(np.int32)) > 128)
        return x[max(0, live[0] - 480) : live[-1] + 481]

    def silence(seconds):
        return np.zeros(round(RATE * seconds), dtype="<i2")

    # First and second question audio are byte-identical. The third is referential.
    cases = [
        (
            "swap-withhold",
            [original, original, follow],
            [4.2, 4.2],
            ["seven", "eleven", "unknown"],
        ),
        ("barge", [original, badge], [1.15], ["seven", "east"]),
        ("mid-speech-swap", [original], [], ["seven", "eleven"]),
    ]
    panel = []
    for name, questions, gaps, targets in cases:
        parts = [silence(1.4)]
        for i, x in enumerate(questions):
            parts.append(trimmed(x))
            parts.append(
                silence(
                    gaps[i]
                    if i < len(gaps)
                    else (6.0 if name == "mid-speech-swap" else 4.0)
                )
            )
        audio = np.concatenate(parts)
        write_wav(out / (name + ".wav"), audio)
        panel.append({"name": name, "targets": targets, "seconds": len(audio) / RATE})
    (out / "panel.json").write_text(json.dumps(panel, indent=2) + "\n")


def score(panel, traces, out):
    out.mkdir(parents=True, exist_ok=False)
    transcribe = load_transcriber(Path("work/whisper-small.en"), "cpu")
    results = []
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
        assert len(frames) == len(pcm)
        replies = []
        events = trace["events"]
        publications = {e["revision"]: e for e in events if e["kind"] == "visible"}
        for publication in publications.values():
            publication.setdefault(
                "encoded_to_visible_ms",
                round(
                    publication["result_to_visible_ms"] - publication["encode_ms"], 3
                ),
            )
        for e in [e for e in events if e["kind"] == "grounded"]:
            idx = [i for i, f in enumerate(frames) if f["played_epoch"] == e["epoch"]]
            audio = pcm[idx].flatten()
            active = np.flatnonzero(abs(audio.astype(np.int32)) > 128)
            heard = ""
            first = None
            last = None
            if len(active):
                path = out / f"{case['name']}-{e['epoch']}.wav"
                write_wav(path, np.pad(audio[: active[-1] + 1], (0, RATE // 2)))
                heard = transcribe(path)
                first = idx[active[0] // FRAME] * FRAME + int(active[0] % FRAME)
                last = idx[active[-1] // FRAME] * FRAME + int(active[-1] % FRAME)
            replies.append(
                {
                    "label": e["label"],
                    "revision": e["revision"],
                    "tick": e["tick"],
                    "last_rendered_sample": last,
                    "first_rendered_sample": first,
                    "transcript": heard,
                    "spoken": transcript_fact(heard),
                }
            )
        barge = case["name"] == "barge"
        mid_swap = case["name"] == "mid-speech-swap"
        checks = {
            "capture": summary["capture_contiguous"]
            and summary["missing_mic_samples"] == 0,
            "playout": summary["late_packets"] == summary["playout_misses"] == 0,
            "labels": [r["label"] for r in replies] == case["targets"],
            "spoken": (
                [r["spoken"] for r in replies][1:] == case["targets"][1:]
                if barge or mid_swap
                else [r["spoken"] for r in replies] == case["targets"]
            ),
            "causal": all(
                r["revision"] in publications
                and publications[r["revision"]]["tick"] <= r["tick"]
                for r in replies
            ),
            "cuts": len(summary["corrections"]) == int(barge)
            and all(
                c.get("audible_overlap") and 0 <= c["stop_ms"] <= 160
                for c in summary["corrections"]
            ),
            "stopped": summary["stopped_by_client"],
        }
        if mid_swap:
            checks["changed_during_answer"] = (
                len(replies) == 2
                and len([e for e in events if e["kind"] == "question"]) == 1
                and replies[0]["first_rendered_sample"] is not None
                and replies[0]["first_rendered_sample"]
                < publications[replies[1]["revision"]]["tick"] * FRAME
                and replies[0]["last_rendered_sample"]
                < replies[1]["first_rendered_sample"]
            )
        results.append(
            {
                "case": case["name"],
                "checks": checks,
                "summary": summary,
                "publications": list(publications.values()),
                "replies": replies,
            }
        )
    (out / "report.json").write_text(json.dumps(results, indent=2) + "\n")
    print([(r["case"], r["checks"]) for r in results])
    return all(all(r["checks"].values()) for r in results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["build", "score"])
    p.add_argument("panel", type=Path)
    p.add_argument("--traces", type=Path, default=Path("runs/b3-live-qualified"))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.mode == "build":
        build(a.panel)
    else:
        raise SystemExit(0 if score(a.panel, a.traces, a.out) else 1)
