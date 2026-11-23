"""Paced duplex trials with spoken corrections, delayed tools and counterfactual facts."""

import argparse
import hashlib
import json
import time
import wave
from pathlib import Path

import torch

from experiments.phase_a.tool_replay.code.run import PACK, lookup
from experiments.runs import new_run_path

from .model import FRAME, RATE
from .session import Session, load
from .train import DATA, utterance

CHECKPOINT = Path(__file__).resolve().parents[1] / "results/voice-policy/policy.pt"
PERIOD = FRAME / RATE


def wav(path, frames):
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", "PCM"))
        f.writeframes(torch.stack(frames).numpy().astype("<i2").tobytes())


def trial(mode, model, bank, paths, commands, out):
    pack = json.loads(PACK.read_text())
    if mode == "swap":
        pack["documents"][0]["latest_events"] = ["Departure moved to 14:30 UTC."]

    def delay(epoch, op):
        return 1.9 if mode == "stale" and epoch == 1 and op == "SEARCH" else 0.12

    session = Session(
        model, bank, pack, delay, tools=mode in ("interrupt", "stale", "no-tool")
    )
    first = commands["hello"] if mode == "no-tool" else commands["alpha"]
    correction = None
    inputs, outputs, units, epochs, work, lateness = [], [], [], [], [], []
    injection_tick = 45
    start = time.monotonic()
    try:
        for i in range(145):
            time.sleep(max(0, start + (i + 1) * PERIOD - time.monotonic()))
            frame = torch.zeros(FRAME, dtype=torch.int16)
            if 4 <= i < 4 + len(first):
                frame = first[i - 4]
            if (
                mode == "interrupt"
                and correction is None
                and len(units) >= 8
                and all(units[-8:])
            ):
                correction = i
            if mode == "stale" and i == 29:
                correction = i
            if correction is not None and 0 <= i - correction < len(commands["bravo"]):
                frame = commands["bravo"][i - correction]
            if i == injection_tick and mode in ("inject", "swap"):
                record = lookup(
                    pack,
                    {
                        "op": "READ",
                        "source_id": "shipment_A148",
                        "section": "latest_events",
                        "window": 1,
                    },
                )
                assert session.inject(record)
            begin = time.monotonic()
            output, unit = session.step(frame)
            done = time.monotonic()
            inputs.append(frame)
            outputs.append(output)
            epochs.append(session.epoch)
            units.append(unit)
            work.append((done - begin) * 1000)
            lateness.append((done - start - (i + 1) * PERIOD) * 1000)
    finally:
        session.close()
    wav(out / f"{mode}-user.wav", inputs)
    wav(out / f"{mode}-assistant.wav", outputs)
    expected = 1 if mode in ("interrupt", "stale", "swap") else 0
    final = [u for u, e in zip(units, epochs) if u and e == epochs[-1]]
    events = session.events
    records = [e for e in events if e["kind"] == "evidence"]
    interrupts = [e for e in events if e["kind"] == "barge_in"]
    checks = {
        "complete": len(inputs) == len(outputs) == 145,
        "grounded_speech": (
            not any(units)
            if mode in ("withheld", "no-tool")
            else final == paths[expected]
        ),
        "no_early_answer": all(
            any(e["epoch"] == epochs[i] and e["tick"] <= i + 1 for e in records)
            for i, u in enumerate(units)
            if u
        ),
    }
    if mode in ("stale", "interrupt"):
        checks["corrected_request"] = bool(
            records
            and records[-1]["record"]["source_id"] == "shipment_A184"
            and [op["op"] for op in records[-1]["calls"]] == ["SEARCH", "READ"]
        )
    if mode == "interrupt":
        checks["cancel_while_speaking"] = bool(
            interrupts and interrupts[0]["tick"] == correction + 1
        )
    if mode == "stale":
        checks["obsolete_result_dropped"] = any(e["kind"] == "stale" for e in events)
    if mode == "no-tool":
        checks["no_gate"] = not any(e["kind"] == "gate" for e in events)
    checks["all_ticks_within_period"] = max(lateness) < PERIOD * 1000
    result = {
        "mode": mode,
        "checks": checks,
        "input_frames": len(inputs),
        "output_frames": len(outputs),
        "input_pcm_sha256": hashlib.sha256(
            torch.stack(inputs).numpy().tobytes()
        ).hexdigest(),
        "assistant_units": units,
        "events": events,
        "max_step_ms": round(max(work), 2),
        "max_submission_lateness_ms": round(max(lateness), 2),
        "correction_input_tick": correction,
        "final_epoch_units": final,
    }
    print(mode, checks, flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    p.add_argument("--out", type=Path, default=new_run_path(__file__))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    model, bank, paths = load(args.checkpoint)
    voice = json.loads(DATA.read_text())["replay_voice"]
    commands = {word: utterance(word, voice) for word in ("alpha", "bravo", "hello")}
    session = Session(model, bank, json.loads(PACK.read_text()))
    session.step(torch.zeros(FRAME, dtype=torch.int16))
    session.close()
    report = {
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "frame_ms": 40,
        "voice": voice,
        "trials": [],
    }
    for mode in ("interrupt", "stale", "inject", "swap", "withheld", "no-tool"):
        report["trials"].append(trial(mode, model, bank, paths, commands, args.out))
        (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if all(all(r["checks"].values()) for r in report["trials"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
