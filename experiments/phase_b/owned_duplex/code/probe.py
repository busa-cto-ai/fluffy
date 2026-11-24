"""Pace a talking user independently of playback through the browser audio endpoint."""

import argparse
import asyncio
import hashlib
import json
import struct
import time
import wave
from pathlib import Path

import aiohttp
import numpy as np
import torch

from experiments.runs import new_run_path

from .model import FRAME, RATE
from .replay import CHECKPOINT, PERIOD
from .train import DATA, utterance


def speech_frames(path):
    with wave.open(str(path)) as wav:
        if wav.getparams()[:3] != (1, 2, RATE):
            raise ValueError("Expected mono PCM16 at 24 kHz")
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    frames = np.pad(samples, (0, -len(samples) % FRAME)).reshape(-1, FRAME)
    active = np.flatnonzero(np.mean(frames.astype(float) ** 2, axis=1) > 90**2)
    if not len(active):
        raise ValueError(f"No speech in {path}")
    return frames[active[0] : active[-1] + 1]


async def test(
    port, checkpoint, out, expected_time=None, request_wav=None, correction_wav=None
):
    voice = json.loads(DATA.read_text())["replay_voice"]
    alpha, bravo = (utterance(w, voice).numpy() for w in ("alpha", "bravo"))
    if request_wav:
        alpha = speech_frames(request_wav)
    if correction_wav:
        bravo = speech_frames(correction_wav)
    ticks = len(alpha) + len(bravo) + 125 if request_wav or correction_wav else 145
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    ckpt = torch.load(checkpoint, weights_only=True, map_location="cpu")
    path = ckpt["paths"][1]
    if expected_time:
        if (
            expected_time[:2] not in ckpt["hours"]
            or expected_time[3:] not in ckpt["minutes"]
            or expected_time[2:3] != ":"
        ):
            raise ValueError("Unsupported expected time for composed checkpoint")
        parts = ckpt["segments"]
        path = parts["prefix"] + parts[expected_time[:2]] + parts[expected_time[3:]]
    target = ckpt["bank"][path].numpy().tobytes() if "bank" in ckpt else None
    frames, events, arrivals, captured = [], [], [], []
    correction = None
    addr = f"http://127.0.0.1:{port}"
    async with aiohttp.ClientSession() as http:
        for route in ("/", "/audio.js"):
            async with http.get(addr + route) as r:
                r.raise_for_status()
        async with http.ws_connect(addr + "/api/chat") as ws:
            hello = await ws.receive_json(timeout=5)
            if hello["checkpoint"] != digest:
                raise ValueError("Endpoint is serving a different checkpoint")
            start = time.monotonic()

            async def receive():
                async for msg in ws:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        events.append(msg.json())
                    elif msg.type == aiohttp.WSMsgType.BINARY:
                        seq, epoch = struct.unpack("<II", msg.data[:8])
                        if seq != len(frames) + 1 or len(msg.data) != FRAME * 2 + 8:
                            raise ValueError("Missing or malformed audio output")
                        frames.append((epoch, msg.data[8:]))
                        arrivals.append(time.monotonic() - start)

            reader = asyncio.create_task(receive())
            try:
                for i in range(ticks):
                    await asyncio.sleep(
                        max(0, start + (i + 1) * PERIOD - time.monotonic())
                    )
                    frame = np.zeros(FRAME, dtype="<i2")
                    if 4 <= i < 4 + len(alpha):
                        frame = alpha[i - 4]
                    if correction is None and len(frames) > 4:
                        recent = np.frombuffer(frames[-1][1], dtype="<i2").astype(float)
                        if np.mean(recent**2) ** 0.5 > 250:
                            correction = i
                    if correction is not None and 0 <= i - correction < len(bravo):
                        frame = bravo[i - correction]
                    await ws.send_bytes(frame.tobytes())
                    captured.append(frame.tobytes())
                deadline = time.monotonic() + 2
                while (
                    len(frames) < len(captured)
                    and not reader.done()
                    and time.monotonic() < deadline
                ):
                    await asyncio.sleep(0.01)
            finally:
                await ws.close()
                await reader
    cuts = [e for e in events if e["kind"] == "barge_in"]
    records = [e["record"]["source_id"] for e in events if e["kind"] == "evidence"]
    audio = b"".join(f for _, f in frames)
    last_audio = b"".join(
        f for epoch, f in frames if cuts and epoch >= cuts[0]["epoch"]
    )
    cut = cuts[0]["tick"] - 1 if cuts else None
    checks = {
        "all_frames": len(frames) == len(captured) == ticks,
        "cut_on_first_input_frame": cut is not None and cut == correction,
        "fade_to_zero": cut is not None and not any(frames[cut][1][120 * 2 :]),
        "correct_sources": records == ["shipment_A148", "shipment_A184"],
    }
    recordings = {"user": b"".join(captured), "assistant": audio}
    if target is not None:
        checks["corrected_audio"] = target in last_audio
    else:
        # Per-tick synthesis depends on the live policy state. Save the corrected
        # reply for blinded ASR, starting at the accepted correction's evidence.
        corrected = next(
            (
                e
                for e in events
                if cuts
                and e["kind"] == "evidence"
                and e["epoch"] >= cuts[0]["epoch"]
                and e["record"]["source_id"] == "shipment_A184"
            ),
            None,
        )
        reply = (
            b"".join(
                f
                for epoch, f in frames[corrected["tick"] - 1 :]
                if epoch == corrected["epoch"]
            )
            if corrected
            else b""
        )
        checks["audible_after_correct_evidence"] = bool(
            reply
            and np.abs(np.frombuffer(reply, dtype="<i2").astype(float)).max() > 250
        )
        if reply:
            recordings["corrected-reply"] = reply
    for name, pcm in recordings.items():
        with wave.open(str(out / f"{name}.wav"), "wb") as w:
            w.setparams((1, 2, RATE, 0, "NONE", "PCM"))
            w.writeframes(pcm)
    result = {
        "checkpoint_sha256": digest,
        "port": port,
        "request_wav": str(request_wav) if request_wav else None,
        "correction_wav": str(correction_wav) if correction_wav else None,
        "expected_time": expected_time or "14:30",
        "checks": checks,
        "input_frames": len(captured),
        "output_frames": len(frames),
        "events": events,
        "correction_input_tick": correction,
        "capture_frame_start_to_fade_received_ms": round(
            (arrivals[cut] - correction * PERIOD) * 1000, 2
        )
        if cut is not None and correction is not None
        else None,
    }
    (out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(checks, flush=True)
    return all(checks.values())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--expected-time", help="corrected time in an alternate fixture, HH:MM"
    )
    p.add_argument("--request-wav", type=Path)
    p.add_argument("--correction-wav", type=Path)
    p.add_argument("--port", type=int, default=9000)
    p.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    p.add_argument("--out", type=Path, default=new_run_path(__file__))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    raise SystemExit(
        0
        if asyncio.run(
            test(
                args.port,
                args.checkpoint,
                args.out,
                args.expected_time,
                args.request_wav,
                args.correction_wav,
            )
        )
        else 1
    )
