"""Compare continuous Mimi reconstruction of a phrase and its joined word controls."""

import argparse
import json
import wave
from pathlib import Path

from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.codec import FRAME, RATE, MimiCodec

from .score import spoken_words


def compare(scored, controls, out, device, weights):
    out.mkdir(parents=True, exist_ok=False)
    report = json.loads((scored / "score.json").read_text())
    codec = MimiCodec(device)
    cases = []
    for i, sample in enumerate(report["cases"]):
        cases.append({"text": sample["text"]})
        for name, source in [
            ("continuous", scored / f"control-{i:02}.wav"),
            ("joined", controls / f"joined-{i:02}.wav"),
        ]:
            dest = out / f"{name}-{i:02}.wav"
            with (
                wave.open(str(source)) as wav,
                wave.open(str(dest), "wb") as target,
                codec.stream(),
            ):
                target.setparams((1, 2, RATE, 0, "NONE", "PCM"))
                while pcm := wav.readframes(FRAME):
                    decoded, _ = codec.encode_decode(pcm)
                    target.writeframes(decoded)
    asr = load_transcriber(weights, device)
    for i, case in enumerate(cases):
        for name in ("continuous", "joined"):
            case[name] = asr(out / f"{name}-{i:02}.wav")
    counts = {
        name: sum(spoken_words(c[name]) == spoken_words(c["text"]) for c in cases)
        for name in ("continuous", "joined")
    }
    (out / "boundaries.json").write_text(
        json.dumps({"exact": counts, "cases": cases}, indent=2) + "\n"
    )
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scored", type=Path)
    parser.add_argument("controls", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--whisper", type=Path, default=Path("work/whisper-small.en"))
    parser.add_argument("--device", default="cuda")
    a = parser.parse_args()
    compare(a.scored, a.controls, a.out, a.device, a.whisper)
