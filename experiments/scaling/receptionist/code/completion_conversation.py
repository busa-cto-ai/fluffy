"""Score causal endpoint decisions against two annotated channels of a Map Task dialogue."""

import argparse
import wave
import zipfile
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import torch
from scipy.signal import firwin, upfirdn

from experiments.phase_b.b2_duplex.code.listener import QUIET_TICKS, features
from src.admission import file_hash
from src.codec import FRAME, RATE, MimiCodec

from .completion_training import voiced_frames
from .corpus import ROOT, WORK, write_json
from .listener_review import read
from .reasoning_data import BASE
from .retrieval import catalogue
from .session import Session
from .turn_completion import CompletionGate
from .voice import CODEC
from .weekday_fit import parent_listener


def load_conversation(dialogue):
    source = WORK.parent / "data-review/selection"
    cfg = read(ROOT.parents[2] / "datasets/review/first-fit.json")["map_task"]
    record = read(ROOT.parents[2] / "datasets/review/map-task-endpoints.json")
    wav = source / "q1ec1.mix.wav"
    if dialogue != "q1ec1":
        item = record["dialogues"][dialogue]
        cfg = {
            "audio_sha256": item["sha256"],
            "annotations_sha256": record["annotations_sha256"],
        }
        wav = WORK / "map-task-confirmation" / (dialogue + ".mix.wav")
    archive = source / "hcrcmaptask.nxtformatv2-2.zip"
    if cfg["audio_sha256"] != file_hash(wav) or cfg["annotations_sha256"] != file_hash(
        archive
    ):
        raise ValueError(
            "Map Task source differs from the reviewed development conversation"
        )
    with wave.open(str(wav)) as fp:
        if (fp.getframerate(), fp.getsampwidth(), fp.getnchannels()) != (20000, 2, 2):
            raise ValueError("Unexpected stereo clock or encoding")
        stereo = np.frombuffer(fp.readframes(fp.getnframes()), dtype="<i2").reshape(
            -1, 2
        )
    # Causal 20 -> 24 kHz FIR. Both channels and the word annotations share
    # the same 60/120000 s filter delay. Preserve the recorded gain.
    taps = 6 * firwin(121, 1 / 6, window=("kaiser", 5.0))
    pcm = np.clip(
        np.rint(upfirdn(taps, stereo, up=6, down=5, axis=0)), -32768, 32767
    ).astype("<i2")
    pcm = np.pad(pcm, ((0, -len(pcm) % FRAME), (0, 0))).reshape(-1, FRAME, 2)
    words = {}
    with zipfile.ZipFile(archive) as z:
        inventory = ElementTree.fromstring(
            z.read("maptaskv2-2/Data/corpus-resources/maptask-corpus.xml")
        )
        entries = {c.get("id"): c for c in inventory.findall("conv")}

        def speakers(name):
            return {
                v.attrib["role"]: v.attrib["href"].split("#id(")[1].rstrip(")")
                for v in entries[name]
            }

        if dialogue != "q1ec1":
            admitted = record["dialogues"]
            if (
                any(
                    speakers(name) != value["participants"]
                    for name, value in admitted.items()
                )
                or len(
                    {
                        s
                        for name in ["q1ec1", *admitted]
                        for s in speakers(name).values()
                    }
                )
                != 6
            ):
                raise ValueError("Confirmation participant assignment changed")
        for role in ("g", "f"):
            root = ElementTree.fromstring(
                z.read(
                    f"maptaskv2-2/Data/timed-units/{dialogue}.{role}.timed-units.xml"
                )
            )
            words[role] = [
                {
                    "id": w.get("id"),
                    "utt": w.get("utt"),
                    "start": float(w.attrib["start"]) + 0.0005,
                    "end": float(w.attrib["end"]) + 0.0005,
                }
                for w in root.findall("tu")
            ]
    signal = pcm.reshape(-1, 2)
    active = {role: np.zeros(len(signal), dtype=bool) for role in words}
    for role, units in words.items():
        for w in units:
            active[role][round(w["start"] * RATE) : round(w["end"] * RATE)] = True
    levels = {
        role: (
            10
            * np.log10(
                (
                    signal[mask & ~active["f" if role == "g" else "g"]].astype(
                        np.float64
                    )
                    ** 2
                ).mean(0)
                / 32768**2
            )
        ).tolist()
        for role, mask in active.items()
    }
    channels = {role: int(np.argmax(v)) for role, v in levels.items()}
    if len(set(channels.values())) != 2:
        raise ValueError("Speaker channels could not be distinguished")
    return (
        pcm,
        words,
        {
            **cfg,
            "role_channels": channels,
            "solo_level_dbfs": levels,
            "participants": speakers(dialogue),
        },
    )


def matched_pauses(frames, words, other, tolerance):
    active = voiced_frames(frames)
    candidates = [(a, b) for a, b in pairwise(active) if b - a > QUIET_TICKS]
    paired = []
    used = set()
    for a, b in candidates:
        lo, hi = (a + 1) * FRAME / RATE, b * FRAME / RATE
        nearby = [
            (left, right)
            for left, right in pairwise(words)
            if left["utt"]
            and right["utt"]
            and right["start"] > left["end"]
            and abs(left["end"] - lo) <= tolerance
            and abs(right["start"] - hi) <= tolerance
        ]
        if len(nearby) != 1:
            continue
        left, right = nearby[0]
        pair = (left["id"], right["id"])
        if pair in used:
            raise ValueError("Word gap matched twice")
        used.add(pair)
        paired.append(
            {
                "last_voiced": int(a),
                "next_voiced": int(b),
                "quiet_ticks": int(b - a - 1),
                "within_utterance": left["utt"] == right["utt"],
                "units": list(pair),
                "partner_spoke": any(w["start"] < hi and w["end"] > lo for w in other),
            }
        )
    return paired, len(candidates)


@torch.inference_mode()
def evaluate(run, device, sweep=False, dialogue="q1ec1"):
    pcm, words, cfg = load_conversation(dialogue)
    codec = MimiCodec(device, weights=CODEC)
    listener = parent_listener().to(device)
    streams = []
    with codec.model.streaming(2):
        for frame in pcm:
            x = (
                torch.from_numpy(frame.T.copy()).to(device, dtype=torch.float32)[
                    :, None
                ]
                / 32768
            )
            streams.append(features(codec, codec.model.encode(x))[:, 0].float().cpu())
    bank = torch.stack(streams, dim=1).to(device)
    pack = catalogue("development", 0, 1)[0]
    raw = []
    results = {}
    policies = [
        ("320ms", None, 0),
        ("480ms", None, 2),
        ("duration", "duration", 2),
        ("acoustic", "acoustic", 2),
    ]
    if sweep:
        policies.extend(
            (
                f"{kind}-{ticks * 80}ms",
                None if kind == "fixed" else kind,
                ticks - QUIET_TICKS,
            )
            for ticks in (8, 12, 16)
            for kind in ("fixed", "acoustic")
        )
    elif dialogue != "q1ec1":
        policies.extend([("fixed-960ms", None, 8), ("acoustic-960ms", "acoustic", 8)])
    for role, index in cfg["role_channels"].items():
        trace_by_arm = {}
        for arm, kind, grace in policies:
            gate = (
                None
                if kind is None
                else CompletionGate.load(
                    run / kind / "completion.pt", BASE / "listener.pt", device
                )
            )
            engine = SimpleNamespace(
                input=codec, device=device, listener=listener, completion=gate
            )
            scene = Session(
                engine,
                pack,
                endpoint_grace_ticks=0 if gate is not None else grace,
                completion_grace_ticks=grace,
            )
            # No use for a receptionist handbook answer in a map-navigation
            # dialogue. Record the actual point where this session would commit.
            scene.decide = lambda _: [{"kind": "lookup"}]
            events = []
            try:
                for frame, vector in zip(pcm[:, :, index], bank[index], strict=True):
                    events.extend(scene.step_features(frame, vector)[2])
            finally:
                scene.close()
            trace_by_arm[arm] = (
                {e["tick"] for e in events if e["kind"] == "lookup"},
                {
                    e["tick"]: e["commit"]
                    for e in events
                    if e["kind"] == "turn_completion"
                },
            )
        for ms in (80, 160):
            paired, total = matched_pauses(
                pcm[:, :, index],
                words[role],
                words["f" if role == "g" else "g"],
                ms / 1000,
            )
            counts = defaultdict(Counter)
            for p in paired:
                a, b = p["last_voiced"], p["next_voiced"]
                tick = a + QUIET_TICKS
                item = {**p, "role": role, "arms": {}}
                for arm, (commits, flags) in trace_by_arm.items():
                    immediate = tick in commits
                    if flags and flags[tick] != immediate:
                        raise ValueError(
                            "Boundary prediction differs from the clock decision"
                        )
                    ends = [t for t in commits if tick <= t < b]
                    if len(ends) > 1:
                        raise ValueError(
                            "Multiple commitments inside one quiet interval"
                        )
                    ended = bool(ends)
                    latency = (ends[0] - a) * 80 if ends else None
                    desired = not p["within_utterance"]
                    item["arms"][arm] = {
                        "immediate": immediate,
                        "ended_before_continuation": ended,
                        "commit_after_ms": latency,
                    }
                    for subset in (
                        "all",
                        "within" if not desired else "between",
                        "short" if p["quiet_ticks"] < 6 else "long",
                    ):
                        c = counts[arm, subset]
                        c["total"] += 1
                        c["correct_at_320ms"] += immediate == desired
                        c["correct_effective"] += ended == desired
                        if desired and ended:
                            c["sum_true_boundary_latency_ms"] += latency
                if ms == 160:
                    raw.append(item)
            results[f"{role}-{ms}ms"] = {
                "rms_pauses": total,
                "matched": len(paired),
                "scores": {
                    arm: {
                        k: dict(counts[arm, k])
                        for k in ("all", "within", "between", "short", "long")
                    }
                    for arm in trace_by_arm
                },
            }
    trace = run / ("map-task-sweep.json" if sweep else "map-task-pauses.json")
    if dialogue != "q1ec1":
        trace = run / (dialogue + "-pauses.json")
    write_json(trace, raw)
    write_json(
        ROOT
        / "results"
        / (
            ("turn-completion-" + dialogue + ".json")
            if dialogue != "q1ec1"
            else (
                "turn-completion-wait-sweep.json"
                if sweep
                else "turn-completion-conversation.json"
            )
        ),
        {
            "dialogue": dialogue,
            "participants": cfg["participants"],
            "role_channels": cfg["role_channels"],
            "solo_level_dbfs": cfg["solo_level_dbfs"],
            "audio": cfg["audio_sha256"],
            "annotations": cfg["annotations_sha256"],
            "trace": file_hash(trace),
            "weights": {
                a: file_hash(run / a / "completion.pt")
                for a in ("acoustic", "duration")
            },
            "roles": results,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--dialogue", choices=("q1ec1", "q2ec1", "q3ec1"), default="q1ec1")
    a = p.parse_args()
    if a.sweep and a.dialogue != "q1ec1":
        p.error("The exploratory sweep uses q1ec1 only")
    evaluate(a.run, a.device, a.sweep, a.dialogue)
