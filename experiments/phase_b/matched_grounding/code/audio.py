"""Create the controlled English corpus, fit one acoustic probe, render and transcribe the fixed speaker."""

import argparse
import time
import wave
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from experiments.phase_b.b1_speech.code.build import speech, write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from experiments.phase_b.b2_duplex.code.fit import extract
from experiments.phase_b.b2_duplex.code.listener import Listener, features
from experiments.phase_b.b3_evidence.code.evaluate import transcript_fact
from experiments.phase_b.b4_retrieval.code.session import Engine
from src.admission import Admission, file_hash, row_hash
from src.codec import FRAME, RATE, MimiCodec

from .common import DAYS, FACTS, ROOT, WORK, dump, jsonl, questions


def generate():
    reviews = []
    for split in ("train", "test"):
        root = WORK / split
        root.mkdir(parents=True, exist_ok=True)
        rows = []
        for q in questions(split):
            name = "matched-hours-" + q["id"]
            row = {
                "session_id": name,
                "input_speaker": "flite/" + q["voice"],
                "text": q["text"],
                "wav": name + ".wav",
                "target": DAYS[q["role"]],
            }
            path = root / row["wav"]
            write_wav(
                path, np.pad(speech(q["voice"], q["text"]), (RATE // 8, RATE // 2))
            )
            rows.append(row)
            reviews.append(
                {
                    "kind": "input",
                    "split": split,
                    "id": name,
                    "source": "flite",
                    "language": "en",
                    "input_speaker": row["input_speaker"],
                    "row_sha256": row_hash(row),
                    "input_sha256": file_hash(path),
                    "review": "English question generated from matched_grounding/data/design.json with named CMU English voice.",
                }
            )
        jsonl(root / "manifest.jsonl", rows)
    review_path = Path("datasets/review/matched-hours-v1.jsonl")
    if review_path.exists():
        import json

        if list(map(json.loads, review_path.read_text().splitlines())) != reviews:
            raise ValueError("Generated recordings differ from the registered corpus")
    else:
        jsonl(review_path, reviews)


@torch.inference_mode()
def stream_states(codec, split):
    import json

    root = WORK / split
    samples, durations = [], []
    for row in map(json.loads, (root / "manifest.jsonl").read_text().splitlines()):
        path = root / row["wav"]
        Admission().source(root, row, {"input"}, {split})
        with wave.open(str(path)) as f:
            pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
        frames = np.pad(pcm, (0, (-len(pcm)) % FRAME)).reshape(-1, FRAME)
        vectors = []
        with codec.stream():
            for frame in frames:
                start = time.perf_counter()
                x = torch.tensor(
                    frame / 32768.0, dtype=torch.float32, device=codec.device
                )[None, None]
                vectors.append(features(codec, codec.model.encode(x))[0, 0])
                torch.cuda.synchronize()
                durations.append((time.perf_counter() - start) * 1000)
        active = np.flatnonzero(np.sqrt(np.mean((frames / 32768.0) ** 2, 1)) >= 0.006)
        samples.append(torch.stack(vectors)[max(0, active[0] - 2) : active[-1] + 5])
    return (
        pad_sequence(samples, batch_first=True),
        torch.tensor([len(s) for s in samples], device=codec.device),
        durations,
    )


def fit():
    torch.manual_seed(103)
    device = "cuda"
    codec = MimiCodec(device)
    x, n, y = extract(codec, WORK / "train", "train", np.random.default_rng(103), DAYS)
    model = Listener(x.size(-1), classes=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(450):
        i = torch.randint(len(x), (48,), device=device)
        loss = F.cross_entropy(model(F.dropout(x[i], 0.1, True), n[i]), y[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    torch.save(model.state_dict(), WORK / "listener.pt")
    del x, n, y
    engine = Engine(device)
    report = {"device": torch.cuda.get_device_name(), "day_probe": {}, "voice": {}}
    for split in ("train", "test"):
        x, n, times = stream_states(codec, split)
        with torch.inference_mode():
            role = model(x, n).softmax(-1).cpu()
            topic = engine.questions(x, n).softmax(-1).cpu()
        torch.save({"role": role, "topic": topic}, WORK / (split + "-audio.pt"))
        expected = torch.tensor([q["role"] for q in questions(split)])
        report["day_probe"][split] = {
            "correct": int((role.argmax(-1) == expected).sum()),
            "wavs": len(role),
            "input_tick_ms_p99": float(np.percentile(times[5:], 99)),
        }
    asr = load_transcriber(Path("work/whisper-small.en"), device)
    for label in FACTS:
        wav = WORK / (label + ".wav")
        timings, chunks = [], []
        with torch.inference_mode():
            start = time.perf_counter()
            for chunk in engine.say_fact(label):
                chunks.append(chunk)
                now = time.perf_counter()
                timings.append((now - start) * 1000)
                start = now
        write_wav(wav, torch.cat(chunks).numpy())
        transcript = asr(wav)
        report["voice"][label] = {
            "wav": wav.name,
            "sha256": file_hash(wav),
            "transcript": transcript,
            "spoken": transcript_fact(transcript),
            "output_tick_ms_p99": float(np.percentile(timings[:-1], 99)),
        }
    dump(ROOT / "results/audio.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("generate", "fit"))
    (generate if p.parse_args().step == "generate" else fit)()
