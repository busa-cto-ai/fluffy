"""Compare actual tool requests, then verify end-to-end acoustic generation for unseen times."""

import argparse
import hashlib
import json
import time
import wave
from pathlib import Path

import numpy as np
import torch

from experiments.phase_a.tool_replay.code.run import PACK
from experiments.phase_b.owned_duplex.code.model import FRAME
from experiments.phase_b.owned_duplex.code.replay import CHECKPOINT, wav
from experiments.phase_b.owned_duplex.code.session import Session, load
from experiments.phase_b.owned_duplex.code.train import utterance
from experiments.runs import new_run_path

from .train import DATA


def fresh_frames(word, voice):
    with wave.open(str(DATA.parent / voice / f"{word}.wav")) as f:
        if f.getparams()[:3] != (1, 2, 24000):
            raise ValueError("Expected mono 24 kHz input")
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
    return torch.from_numpy(np.pad(pcm, (0, -len(pcm) % FRAME)).copy()).reshape(
        -1, FRAME
    )


def replay(model, bank, prompt, fact=None):
    pack = json.loads(PACK.read_text())
    if fact is not None:
        pack["documents"][0]["latest_events"] = [
            f"The scheduled departure time is {fact} UTC."
        ]
    session = Session(model, bank, pack, delay=lambda *_: 0)
    silence = torch.zeros(FRAME, dtype=torch.int16)
    outputs, units = [], []
    try:
        for pcm in [silence] * 4 + list(prompt) + [silence] * 120:
            output, unit = session.step(pcm)
            units.append(unit)
            outputs.append(output)
            if session.jobs:
                time.sleep(0.001)
        events = session.events
    finally:
        session.close()
    return events, units, outputs


def evaluate(candidate, out, confirm=False):
    split = json.loads(DATA.read_text())
    torch.set_num_threads(1)
    voices = {
        "alloy": ["alpha", "bravo", "hello", "thanks"],
        split["fresh_voice"]: split["fresh_questions"],
    }
    if confirm:
        panel = json.loads((DATA.parent / "gate_panel.json").read_text())
        voices[panel["confirmation_voice"]] = panel["confirmation_words"]
    gate = {}
    for arm, path in (("original", CHECKPOINT), ("candidate", candidate)):
        model, bank, _ = load(path)
        rows = []
        for voice, words in voices.items():
            for word in words:
                pcm = (
                    utterance(word, voice)
                    if voice == "alloy"
                    else fresh_frames(word, voice)
                )
                events, units, _ = replay(model, bank, pcm)
                required = {"alpha": "shipment_A148", "bravo": "shipment_A184"}.get(
                    word
                )
                calls = [
                    e["record"]["source_id"] for e in events if e["kind"] == "evidence"
                ]
                lookups = sum(e["kind"] == "dispatch" for e in events)
                passed = (
                    calls == [required] and lookups == 1 and any(units)
                    if required
                    else lookups == 0 and not any(units)
                )
                rows.append(
                    {
                        "voice": voice,
                        "word": word,
                        "expected": required,
                        "requests": lookups,
                        "sources": calls,
                        "passed": passed,
                    }
                )
        gate[arm] = rows
    ckpt = torch.load(candidate, weights_only=True, map_location="cpu")
    parts = ckpt["segments"]
    results = []
    prompt = utterance("alpha", "alloy")
    for fact in split["train_times"] + split["test_times"] + ["18:55"]:
        events, units, outputs = replay(model, bank, prompt, fact)
        evidence = [e for e in events if e["kind"] == "evidence"]
        expected = (
            parts["prefix"] + parts[fact[:2]] + parts[fact[3:]]
            if fact != "18:55"
            else []
        )
        actual = [unit for unit in units if unit]
        first = next((i for i, u in enumerate(units) if u), None)
        exact = actual == expected and (
            first is None or units[first : first + len(expected)] == expected
        )
        accepted = (
            len(evidence) == 1 and evidence[0]["record"]["source_id"] == "shipment_A148"
        )
        grounded = first is None or (accepted and first + 1 >= evidence[0]["tick"])
        if fact in split["test_times"]:
            wav(out / f"answer-{fact.replace(':', '')}.wav", outputs)
        results.append(
            {
                "fact": fact,
                "held_out": fact in split["test_times"],
                "observed_units": len(actual),
                "evidence_received": accepted,
                "exact_frames": exact,
                "passed": exact and accepted and grounded,
            }
        )
    report = {
        "checkpoint_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
        "prompt_sha256": hashlib.sha256(prompt.numpy().tobytes()).hexdigest(),
        "gate": gate,
        "times": results,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        "Gate",
        {
            arm: [(r["voice"], r["word"]) for r in rows if not r["passed"]]
            for arm, rows in gate.items()
        },
        "failed times",
        [r["fact"] for r in results if not r["passed"]],
        flush=True,
    )
    return all(r["passed"] for r in gate["candidate"] + results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, default=new_run_path(__file__))
    p.add_argument(
        "--confirm",
        action="store_true",
        help="include the predeclared confirmation voice",
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    raise SystemExit(0 if evaluate(args.checkpoint, args.out, args.confirm) else 1)
