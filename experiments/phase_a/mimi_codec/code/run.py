"""Reconstruct a Phase A WAV one Mimi frame at a time."""
from experiments.runs import new_run_path

import argparse
import sys
import json
import math
from pathlib import Path
import time
import wave

from experiments.audio import GROUP, RATE, SAMPLES

FRAME = GROUP * SAMPLES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--out", type=Path, default=new_run_path(__file__))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, help="PyTorch CPU intra-op threads")
    parser.add_argument("--cpu-bf16", action="store_true", help="use CPU bfloat16 autocast")
    args = parser.parse_args()
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be positive")
    if args.out.exists():
        parser.error("--out must be a new directory")
    import torch
    from experiments.phase_a.mimi_codec.code.codec import MimiCodec

    with wave.open(str(args.wav)) as src:
        if (src.getnchannels(), src.getsampwidth(), src.getframerate()) != (1, 2, RATE):
            parser.error("expected mono 24 kHz PCM16 WAV")
        if not 0 < src.getnframes() <= RATE * 300:
            parser.error("expected up to five minutes of audio")
        codec = MimiCodec(args.device, args.threads, args.cpu_bf16)
        elapsed = []
        tokens = []
        args.out.mkdir(parents=True)
        with wave.open(str(args.out / "reconstruction.wav"), "wb") as output, codec.stream():
            output.setparams((1, 2, RATE, 0, "NONE", "PCM"))
            while pcm := src.readframes(FRAME):
                started = time.perf_counter()
                audio, codes = codec.encode_decode(pcm)
                tokens.append(codes)
                elapsed.append((time.perf_counter() - started) * 1000)
                output.writeframesraw(audio)
        torch.save(torch.cat(tokens, dim=-1), args.out / "codes.pt")
    report = dict(**codec.metadata, frames=len(elapsed),
                  input_samples=src.getnframes(), first_frame_ms=elapsed[0],
                  p95_frame_ms=sorted(elapsed)[math.ceil(.95 * len(elapsed)) - 1],
                  frames_over_80_ms=sum(ms > 80 for ms in elapsed))
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Results saved to {args.out}", file=sys.stderr)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
