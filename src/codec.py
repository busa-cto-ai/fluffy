"""Shared frozen Mimi frame runner for offline and paced measurements."""

import platform
from contextlib import contextmanager, nullcontext

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from moshi.models.loaders import get_mimi

REPO = "kyutai/moshiko-pytorch-bf16"
REVISION = "2bfc9ae6e89079a5cc7ed2a68436010d91a3d289"
WEIGHTS = "tokenizer-e351c8d8-checkpoint125.safetensors"
RATE = 24_000
FRAME = 1920


class MimiCodec:
    def __init__(self, device="cpu", threads=None, cpu_bf16=False, *, weights=None):
        if cpu_bf16 and device != "cpu":
            raise ValueError("--cpu-bf16 requires the CPU device")
        if threads is not None:
            torch.set_num_threads(threads)
        path = weights or hf_hub_download(REPO, WEIGHTS, revision=REVISION)
        self.device = device
        self.model = (
            get_mimi(path, device=device, num_codebooks=8).eval().requires_grad_(False)
        )
        self.cpu_bf16 = cpu_bf16
        if cpu_bf16:
            # Moshi creates its streaming attention cache using the transformer's weight dtype.
            self.model.encoder_transformer.bfloat16()
            self.model.decoder_transformer.bfloat16()
        if (
            self.model.sample_rate != RATE
            or self.model.sample_rate / self.model.frame_rate != FRAME
        ):
            raise ValueError("checkpoint frame rate differs from probe")
        self.metadata = {
            "checkpoint": f"{REPO}@{REVISION}/{WEIGHTS}",
            "torch_version": torch.__version__,
            "device": device,
            "hardware": torch.cuda.get_device_name()
            if device == "cuda"
            else platform.node(),
            "precision": "cpu-bf16-autocast" if cpu_bf16 else "fp32",
            "cpu_threads": torch.get_num_threads(),
            "parameters": sum(p.numel() for p in self.model.parameters()),
        }

    @contextmanager
    def stream(self):
        autocast = (
            torch.autocast("cpu", torch.bfloat16) if self.cpu_bf16 else nullcontext()
        )
        with torch.inference_mode(), self.model.streaming(1), autocast:
            yield self

    def encode_decode(self, pcm):
        if not 0 < len(pcm) <= FRAME * 2 or len(pcm) % 2:
            raise ValueError("expected up to one 80 ms PCM16 frame")
        samples = (
            np.frombuffer(pcm.ljust(FRAME * 2, b"\0"), dtype="<i2").astype("float32")
            / 32768
        )
        codes = self.model.encode(torch.from_numpy(samples).to(self.device)[None, None])
        decoded = self.model.decode(codes)
        if codes.shape != (1, 8, 1) or decoded.shape != (1, 1, FRAME):
            raise RuntimeError("unexpected streaming codec output shape")
        audio = (
            decoded.flatten()
            .float()
            .mul(32768)
            .round()
            .clamp(-32768, 32767)
            .short()
            .cpu()
        )
        return audio.numpy().astype("<i2", copy=False).tobytes()[: len(pcm)], codes[
            0
        ].cpu()
