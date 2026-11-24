"""Render a greedy speech continuation using only a prompt WAV and generated history."""

import json
import wave

import torch

from .codec import FRAME, RATE
from .context import STATUS
from .prepare import encode


@torch.inference_mode()
def render(prompt, out, policy, codec, frames, checkpoint):
    codes, _ = encode(codec, prompt)
    device = policy.book_offsets.device
    codes = codes.to(device=device, dtype=torch.long)
    prev = torch.full_like(codes[:1], policy.c.vocab)
    idle = torch.tensor([STATUS.index("idle")], device=device)
    pending = torch.zeros(1, 4, device=device)
    current = codes[:1]
    cache = None
    with codec.stream(), wave.open(str(out / "output.wav"), "wb") as dst:
        dst.setparams((1, 2, RATE, 0, "NONE", "PCM"))
        for tick in range(len(codes) + frames):
            if tick < len(codes):
                current = codes[tick : tick + 1]
            pcm = codec.model.decode(current.unsqueeze(-1)).flatten()
            if tick >= len(codes):
                samples = pcm.mul(32768).round().clamp(-32768, 32767).short().cpu()
                dst.writeframesraw(samples.numpy().astype("<i2").tobytes())
            if tick + 1 == len(codes) + frames:
                break
            h, cache = policy.core(
                current, prev + int(tick == 0), idle, pending, tick, cache
            )
            if tick + 1 >= len(codes):
                current = policy.speech(h)[1].argmax(-1)
    report = {
        "input": str(prompt),
        "checkpoint": str(checkpoint),
        "prompt_ticks": len(codes),
        "generated_ticks": frames,
        "output_samples": FRAME * frames,
        "mode": "greedy_mono_continuation",
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
