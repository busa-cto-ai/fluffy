"""Clocked computation of Fluffy's measured input, cached reader and fixed neural voice in one loop."""

import time
from pathlib import Path

import numpy as np
import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from experiments.phase_b.b2_duplex.code.listener import Listener, features
from experiments.phase_b.b3_evidence.code.evaluate import transcript_fact
from experiments.phase_b.b3_evidence.code.reader import passage
from experiments.phase_b.b4_retrieval.code.session import Engine
from src.admission import file_hash

from .common import ROOT, WORK, jsonl
from .panel import FRAME, load_pcm, panel
from .retrieval import Published


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    device = "cuda"
    voice = Engine(device)
    probe = Listener(1024, classes=2).eval().to(device)
    probe.load_state_dict(torch.load(WORK / "listener.pt", weights_only=True))
    scorer = load_transcriber(Path("work/whisper-small.en"), device)
    rows, transcriptions = [], {}
    for mode in ("pooled", "token"):
        reader = Published(mode, 17)
        target = WORK / "replay" / mode
        target.mkdir(parents=True, exist_ok=True)
        for case in panel():
            banks = reader.bank([passage(case["passage"], 0)])
            frames = load_pcm(Path(case["wav"]))
            states, pcm, times, speaking = [], [], [], None
            with voice.input.stream():
                for tick in range(case["release"] + case["answer_ticks"]):
                    start = time.perf_counter()
                    frame = (
                        frames[tick]
                        if tick < len(frames)
                        else np.zeros(FRAME, dtype="<i2")
                    )
                    x = torch.tensor(
                        frame / 32768.0, dtype=torch.float32, device=device
                    )[None, None]
                    state = features(voice.input, voice.input.model.encode(x))[0, 0]
                    if max(0, case["first_voiced"] - 2) <= tick <= case["release"]:
                        states.append(state)
                    if tick == case["release"]:
                        seq = torch.stack(states)[None]
                        audio = (
                            probe(seq, torch.tensor([len(states)], device=device))
                            .softmax(-1)
                            .cpu()
                        )
                        label = reader.answer(audio, banks)
                        speaking = voice.say_fact(label)
                    if tick >= case["release"]:
                        # Requery the published bank while playing, as in supplied-evidence sessions.
                        assert reader.answer(audio, banks) == label
                        out = next(speaking, None) if speaking is not None else None
                        if out is None or len(out) != FRAME:
                            if speaking is not None:
                                speaking.close()
                                speaking = None
                            pcm.append(np.zeros(FRAME, dtype="<i2"))
                        else:
                            pcm.append(out.numpy())
                    torch.cuda.synchronize()
                    times.append((time.perf_counter() - start) * 1000)
            if speaking is not None:
                speaking.close()
            wav = target / (case["id"] + ".wav")
            write_wav(wav, np.concatenate(pcm))
            digest = file_hash(wav)
            if digest not in transcriptions:
                transcriptions[digest] = scorer(wav)
            transcript = transcriptions[digest]
            rows.append(
                {
                    "id": case["id"],
                    "mode": mode,
                    "expected": case["expected"],
                    "prediction": label,
                    "spoken": transcript_fact(transcript),
                    "transcript": transcript,
                    "sha256": digest,
                    "ticks": len(times),
                    "over_80ms": sum(t > 80 for t in times),
                    "compute_ms_p99": float(np.percentile(times, 99)),
                }
            )
        jsonl(ROOT / "results/replay-trials.jsonl", rows)
        print(mode, "finished", flush=True)


if __name__ == "__main__":
    run()
