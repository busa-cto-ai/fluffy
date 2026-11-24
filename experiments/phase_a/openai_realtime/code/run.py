"""Replay a synthetic cascade input through a hosted native speech baseline."""
from experiments.runs import new_run_path

import argparse
import sys
import base64
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.parse import urlencode
import wave

from experiments.audio import RATE, SAMPLES, wait_until


def receive(socket):
    event = json.loads(socket.recv(timeout=30))
    if event["type"] == "error":
        raise RuntimeError(event["error"].get("message", "Realtime request failed"))
    return event


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path, help="approved synthetic mono 24 kHz PCM16 WAV")
    parser.add_argument("--out", type=Path, default=new_run_path(__file__))
    parser.add_argument("--model", default="gpt-realtime-mini")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new directory")
    if not os.getenv("OPENAI_API_KEY"):
        parser.error("supply OPENAI_API_KEY using --env-file .env")
    with wave.open(str(args.wav)) as wav:
        if wav.getparams()[:3] != (1, 2, RATE) or not RATE // 10 <= wav.getnframes() <= 30 * RATE:
            parser.error("expected 0.1 to 30 seconds of mono 24 kHz PCM16")
        pcm = wav.readframes(wav.getnframes())

    from websockets.sync.client import connect
    url = "wss://api.openai.com/v1/realtime?" + urlencode({"model": args.model})
    headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}
    fmt = {"type": "audio/pcm", "rate": RATE}
    chunks = []
    transcript = ""
    first = None
    with connect(url, additional_headers=headers, open_timeout=20) as socket:
        socket.send(json.dumps({"type": "session.update", "session": {
            "type": "realtime", "instructions": "Answer the speaker briefly in plain English.",
            "output_modalities": ["audio"], "audio": {
                "input": {"format": fmt, "turn_detection": None},
                "output": {"format": fmt, "voice": "alloy"},
            }}}))
        while receive(socket)["type"] != "session.updated":
            pass
        started = time.monotonic()
        for offset in range(0, len(pcm), SAMPLES * 2):
            chunk = pcm[offset:offset + SAMPLES * 2]
            wait_until(started + (offset + len(chunk)) / (2 * RATE))
            socket.send(json.dumps({"type": "input_audio_buffer.append",
                                    "audio": base64.b64encode(chunk).decode("ascii")}))
        input_end = time.monotonic()
        socket.send('{"type":"input_audio_buffer.commit"}')
        socket.send('{"type":"response.create"}')
        while True:
            event = receive(socket)
            if event["type"] == "response.output_audio.delta":
                decoded = base64.b64decode(event["delta"], validate=True)
                if decoded:
                    if first is None:
                        first = time.monotonic()
                    chunks.append(decoded)
            elif event["type"] == "response.output_audio_transcript.done":
                transcript = event["transcript"]
            elif event["type"] == "response.done":
                if event["response"]["status"] != "completed":
                    raise RuntimeError(f"response status: {event['response']['status']}")
                break
    audio = b"".join(chunks)
    if first is None or len(audio) % 2:
        raise ValueError("incomplete output audio")
    args.out.mkdir(parents=True)
    with wave.open(str(args.out / "response.wav"), "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", "PCM"))
        wav.writeframes(audio)
    report = dict(provider="openai", model=args.model, turn_boundary="manual_end_of_recording",
                  input_pcm_sha256=hashlib.sha256(pcm).hexdigest(), input_samples=len(pcm)//2,
                  output_samples=len(audio)//2, output_transcript=transcript,
                  input_complete_to_first_pcm_ms=(first-input_end)*1000)
    (args.out / "report.json").write_text(json.dumps(report, indent=2)+"\n")
    print(f"Results saved to {args.out}", file=sys.stderr)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
