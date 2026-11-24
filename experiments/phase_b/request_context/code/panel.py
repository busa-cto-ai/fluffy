"""Use the same waveform and the normal duplex session for both checkpoint arms."""

import argparse
import hashlib
import json
import time
import wave
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from experiments.phase_a.tool_replay.code.run import PACK
from experiments.phase_b.owned_duplex.code.model import FRAME, RATE, WINDOW
from experiments.phase_b.owned_duplex.code.replay import CHECKPOINT
from experiments.phase_b.owned_duplex.code.session import Session, load
from experiments.runs import new_run_path

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "data/panel.json").read_text())
CANDIDATE = ROOT.parent / "composed_times/results/calibrated-01/policy.pt"
SOURCES = {"A148": 0, "A184": 1}


@dataclass
class Case:
    name: str
    category: str
    target: str | None
    pcm: np.ndarray
    earliest_sample: int | None = None


def clip(voice, key):
    with wave.open(str(ROOT / "data" / voice / f"{key}.wav")) as wav:
        if wav.getparams()[:3] != (1, 2, RATE):
            raise ValueError("Expected mono PCM16 at 24 kHz")
        x = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    active = np.flatnonzero(np.abs(x.astype(float)) > 100)
    if not len(active):
        raise ValueError("Empty synthetic utterance")
    return x[max(0, active[0] - 480) : active[-1] + 481]


def stimuli(voice, other):
    pieces = {key: clip(voice, key) for key in SPEC["clips"]}
    prefixes = [pieces["request"], pieces["mention"]]
    # Share the suffix at the same absolute sample and codec-tick offset.
    prefix_length = max(map(len, prefixes)) + FRAME
    pad = np.zeros(FRAME, dtype="<i2")
    background = clip(other, "chat")
    yield Case("background", "background", None, background)
    start = RATE // 2
    for word, code in (("alpha", "A148"), ("bravo", "A184")):
        name = pieces[word]
        yield Case(word, "keyword", code, name, 0)
        for kind in ("request", "mention"):
            target = code if kind == "request" else None
            yield Case(f"{word}-{kind}", kind, target, pieces[f"{word}_{kind}"])
            prefix = np.pad(pieces[kind], (prefix_length - len(pieces[kind]), 0))
            suffix = np.concatenate([pieces["common"], pad, name])
            pcm = np.concatenate([prefix, suffix])
            yield Case(
                f"{word}-paired-{kind}",
                f"paired_{kind}",
                target,
                pcm,
                prefix_length + len(suffix) - len(name),
            )
        if start + len(name) > len(background):
            raise ValueError("Background fixture must cover the keyword")
        x = background.astype(float)

        def rms(a):
            return np.sqrt(np.mean(a.astype(float) ** 2))

        gain = 10 ** (6 / 20) * rms(x[start : start + len(name)]) / rms(name)
        x[start : start + len(name)] += gain * name
        x *= min(1.0, 32760 / np.abs(x).max())
        yield Case(f"{word}-mixed", "mixed", code, np.rint(x).astype("<i2"), start)


class Comparison:
    def __init__(self, checkpoints=None):
        if checkpoints is None:
            checkpoints = {"original": CHECKPOINT, "candidate": CANDIDATE}
        self.pack = json.loads(PACK.read_text())
        self.arms = {arm: load(path) for arm, path in checkpoints.items()}
        self.digests = {
            arm: hashlib.sha256(path.read_bytes()).hexdigest()
            for arm, path in checkpoints.items()
        }

    def trial(self, case, *, trace_context=False):
        frames = torch.from_numpy(
            np.pad(case.pcm, (0, -len(case.pcm) % FRAME)).copy()
        ).view(-1, FRAME)
        results = {}
        for arm, (model, bank, paths) in self.arms.items():
            session = Session(model, bank, self.pack, delay=lambda *_: 0)
            silence = torch.zeros(FRAME, dtype=torch.int16)
            units = []
            snapshot = None
            try:
                for frame in [silence] * 4 + list(frames) + [silence] * 120:
                    _, unit = session.step(frame)
                    units.append(unit)
                    if trace_context and session.tick == 4 + len(frames) + 2:
                        with torch.inference_mode():
                            state = model.core(session.acoustic, session.own)
                            recent = session.acoustic[
                                :, -(session.tick - session.onset_tick + 1) :
                            ]
                            snapshot = {
                                "tick": session.tick,
                                "temporal_state_sha256": hashlib.sha256(
                                    state.numpy().tobytes()
                                ).hexdigest(),
                                "recent_acoustic_sha256": hashlib.sha256(
                                    recent.numpy().tobytes()
                                ).hexdigest(),
                                "gate_accepts": model.wants_tool(state, recent),
                                "seeking": session.seeking,
                                "quiet_ticks": session.quiet,
                            }
                    if session.jobs:
                        time.sleep(0.001)
                events = session.events
            finally:
                session.close()
            dispatches = [e["tick"] for e in events if e["kind"] == "dispatch"]
            sources = [
                e["record"]["source_id"] for e in events if e["kind"] == "evidence"
            ]
            early = case.earliest_sample is not None and any(
                (tick - 4) * FRAME <= case.earliest_sample for tick in dispatches
            )
            if case.target is None:
                passed = not dispatches and not any(units)
            else:
                path = paths[SOURCES[case.target]]
                first = next((i for i, x in enumerate(units) if x), len(units))
                passed = (
                    len(dispatches) == 1
                    and not early
                    and sources == [f"shipment_{case.target}"]
                    and units[first : first + len(path)] == path
                    and not any(units[first + len(path) :])
                )
            results[arm] = {
                "passed": bool(passed),
                "dispatch_ticks": dispatches,
                "sources": sources,
                "premature": bool(early),
                "spoken_frames": sum(bool(x) for x in units),
            }
            if snapshot is not None:
                results[arm]["post_utterance"] = snapshot
        return results


def summary(rows):
    scores = defaultdict(lambda: defaultdict(lambda: {"passed": 0, "total": 0}))
    for row in rows:
        for arm, r in row["arms"].items():
            counts = scores[row["category"]][arm]
            counts["passed"] += int(r["passed"])
            counts["total"] += 1
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=new_run_path(__file__))
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    comparison = Comparison()
    rows, pairs = [], []
    for voice, other in (SPEC["voices"], SPEC["voices"][::-1]):
        cases = list(stimuli(voice, other))
        for c in cases:
            rows.append(
                {
                    "voice": voice,
                    "case": c.name,
                    "category": c.category,
                    "target": c.target,
                    "pcm_sha256": hashlib.sha256(c.pcm.tobytes()).hexdigest(),
                    "earliest_sample": c.earliest_sample,
                    "arms": comparison.trial(
                        c, trace_context=c.category.startswith("paired_")
                    ),
                }
            )
        for word in ("alpha", "bravo"):
            a, b = [c.pcm for c in cases if c.name.startswith(f"{word}-paired-")]
            if a.shape != b.shape:
                raise ValueError("Matched lengths differ")
            diff = np.flatnonzero(a != b)
            shared = len(a) - 1 - int(diff[-1])
            subset = [
                r
                for r in rows
                if r["voice"] == voice and r["case"].startswith(f"{word}-paired-")
            ]
            pairs.append(
                {
                    "voice": voice,
                    "word": word,
                    "shared_suffix_samples": shared,
                    "exceeds_core_window": shared > FRAME * WINDOW,
                    "identical_temporal_state": {
                        arm: len(
                            {
                                r["arms"][arm]["post_utterance"][
                                    "temporal_state_sha256"
                                ]
                                for r in subset
                            }
                        )
                        == 1
                        for arm in comparison.arms
                    },
                    "identical_verifier_input": {
                        arm: len(
                            {
                                r["arms"][arm]["post_utterance"][
                                    "recent_acoustic_sha256"
                                ]
                                for r in subset
                            }
                        )
                        == 1
                        for arm in comparison.arms
                    },
                    "both_correct": {
                        arm: all(r["arms"][arm]["passed"] for r in subset)
                        for arm in comparison.arms
                    },
                }
            )
    report = {
        "source": "synthetic",
        "checkpoints": comparison.digests,
        "rows": rows,
        "summary": summary(rows),
        "pairs": pairs,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"]), flush=True)


if __name__ == "__main__":
    main()
