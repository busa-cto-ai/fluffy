"""Exercise the same local WebSocket as Kyutai's microphone UI using synthetic speech."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import time
import wave

from experiments.audio import RATE
from experiments.runs import new_run_path
from experiments.phase_a.moshiko_reference.code.serve import REPO, REVISION

FIXTURE = Path(__file__).resolve().parents[2] / "openai_cascade/data/correction.wav"


async def trial(port, out, fixture=FIXTURE):
    import aiohttp
    import numpy as np
    import sphn
    with wave.open(str(fixture)) as wav:
        if wav.getparams()[:3] != (1, 2, RATE):
            raise ValueError("expected mono 24 kHz PCM16")
        pcm = wav.readframes(wav.getnframes())
    question = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768
    samples = np.concatenate((np.zeros(RATE, dtype="float32"), question, np.zeros(8*RATE, dtype="float32")))
    encoder = sphn.OpusStreamWriter(RATE)
    decoder = sphn.OpusStreamReader(RATE)
    output, text, arrivals = [], [], []
    async with aiohttp.ClientSession() as health:
        async with health.get(f"http://127.0.0.1:{port}/") as page:
            page.raise_for_status()
            if "<html" not in (await page.text()).lower():
                raise RuntimeError("browser UI did not serve HTML")
    async with aiohttp.ClientSession() as client, client.ws_connect(f"http://127.0.0.1:{port}/api/chat") as ws:
        if await ws.receive_bytes(timeout=15) != b"\0":
            raise RuntimeError("server did not acknowledge audio session")
        started = time.monotonic()

        async def receive():
            async for msg in ws:
                if msg.type != aiohttp.WSMsgType.BINARY:
                    continue
                kind, payload = msg.data[:1], msg.data[1:]
                if kind == b"\x01":
                    chunk = decoder.append_bytes(payload)
                    if chunk.size:
                        output.append(chunk.copy())
                        arrivals.append(time.monotonic() - started)
                elif kind == b"\x02":
                    text.append(payload.decode())

        receiving = asyncio.create_task(receive())
        try:
            for i in range(0, len(samples), 1920):
                chunk = samples[i:i + 1920]
                await asyncio.sleep(max(0, started + (i + len(chunk))/RATE - time.monotonic()))
                payload = encoder.append_pcm(chunk)
                if payload:
                    await ws.send_bytes(b"\x01" + payload)
            await asyncio.sleep(0.5)
        finally:
            await ws.close()
            await receiving
    if not output:
        raise RuntimeError("no model audio received")
    rendered = np.concatenate(output)
    with wave.open(str(out / "response.wav"), "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", "PCM"))
        wav.writeframes((rendered.clip(-1, 32767/32768)*32768).round().astype("<i2").tobytes())
    report = dict(browser_ui_http=200, model=REPO, revision=REVISION, input_pcm_sha256=hashlib.sha256(pcm).hexdigest(),
                  input_seconds=len(samples)/RATE, question_onset_s=1, question_duration_s=len(question)/RATE,
                  output_seconds=len(rendered)/RATE, first_decoded_audio_s=arrivals[0],
                  output_peak=float(np.abs(rendered).max()), model_text="".join(text).strip(),
                  audio_received_while_sending=any(t < len(samples)/RATE for t in arrivals))
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return bool(report["model_text"] and report["audio_received_while_sending"] and report["output_peak"] > .01)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wav", type=Path, default=FIXTURE)
    p.add_argument("--port", default=8998, type=int)
    p.add_argument("--out", type=Path, default=new_run_path(__file__))
    args = p.parse_args()
    args.out.mkdir(parents=True)
    print(args.out, flush=True)
    return 0 if asyncio.run(trial(args.port, args.out, args.wav)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
