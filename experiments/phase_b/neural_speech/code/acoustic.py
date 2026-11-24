"""A phoneme-conditioned acoustic-token predictor and causal source-filter decoder."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.phase_b.owned_duplex.code.model import DIM, FRAME, RATE

HOP = FRAME // 4
FFT = 1024
BANDS = 96


def quantize(x):
    return (x.clamp(0, 1) * 255).round().to(torch.uint8)


def analyze(pcm, rate):
    """Teacher targets at the centers of 10 ms subframes, used during training only."""
    x = F.interpolate(
        pcm.float()[None, None] / 32768,
        scale_factor=RATE / rate,
        mode="linear",
        align_corners=False,
    ).flatten()
    frames = F.pad(x, (FFT // 2 - HOP // 2, FFT // 2 + HOP // 2)).unfold(0, FFT, HOP)
    power = frames.square().mean(-1).clamp_min(1e-12)
    spectrum = torch.fft.rfft(frames * torch.hann_window(FFT)).abs().clamp_min(1e-5)
    cepstrum = torch.fft.irfft(spectrum.log())
    lifter = torch.zeros(FFT)
    ramp = 0.5 + 0.5 * torch.cos(torch.linspace(0, math.pi, 45))
    lifter[:45], lifter[-44:] = ramp, ramp[1:].flip([0])
    envelope = torch.fft.rfft(cepstrum * lifter).real
    shape = F.interpolate(
        envelope[:, None], size=BANDS, mode="linear", align_corners=True
    )[:, 0]
    shape = shape - shape.max(-1, keepdim=True).values
    centered = frames - frames.mean(-1, keepdim=True)
    ac = torch.fft.irfft(torch.fft.rfft(centered, n=FFT * 2).abs().square(), n=FFT * 2)
    lags = torch.arange(60, 241)
    norm = F.pad(centered.square().cumsum(-1), (1, 0))
    corr = ac[:, lags] / (
        (norm[:, FFT - lags] * (norm[:, -1:] - norm[:, lags])).clamp_min(1e-10).sqrt()
    )
    peaks = (corr >= F.max_pool1d(corr[:, None], 9, stride=1, padding=4)[:, 0]) & (
        corr >= corr.amax(-1, keepdim=True) * 0.93
    )
    best = peaks.long().argmax(-1)
    periodic = ((corr.gather(1, best[:, None]) - 0.28) / 0.54).clamp(0, 1)
    pitch = ((RATE / lags[best]).log2() - math.log2(100)) / 2
    level = (power.log10() * 10 + 80) / 80
    return quantize(
        torch.cat([(shape + 10) / 10, level[:, None], pitch[:, None], periodic], dim=-1)
    )


class AcousticHead(nn.Module):
    def __init__(self, phones):
        super().__init__()
        self.phones = nn.Embedding(phones, 32)
        self.net = nn.Sequential(
            nn.Linear(3 * 32 + 3 + DIM, 160),
            nn.SiLU(),
            nn.Linear(160, 160),
            nn.SiLU(),
            nn.Linear(160, BANDS + 3),
        )

    def forward(self, phones, position, state):
        phase = torch.stack(
            [position, (position * math.pi).sin(), (position * math.pi).cos()], -1
        )
        return self.net(
            torch.cat([self.phones(phones).flatten(-2), phase, state], -1)
        ).sigmoid()


class Synthesizer:
    """Per-stream pitch phase, noise generator and filter overlap. No audio inventory."""

    def __init__(self):
        self.noise = torch.Generator().manual_seed(512)
        self.reset()

    def reset(self):
        self.tail = torch.zeros(FFT - HOP)
        self.phase = 0.0
        self.noise.manual_seed(512)

    def render(self, tokens):
        code = tokens.float() / 255
        shape = F.interpolate(
            (code[:, :BANDS] * 10 - 10)[:, None],
            size=FFT // 2 + 1,
            mode="linear",
            align_corners=True,
        )[:, 0]
        # Minimum-phase FIR from the predicted smoothed log-magnitude envelope.
        cepstrum = torch.fft.irfft(shape)
        cepstrum[:, 1 : FFT // 2] *= 2
        cepstrum[:, FFT // 2 + 1 :] = 0
        impulse = torch.fft.irfft(torch.fft.rfft(cepstrum).exp())[:, : FFT - HOP + 1]
        impulse = F.normalize(impulse, dim=-1)
        levels = 10 ** ((code[:, BANDS] * 80 - 80) / 20)
        pitch = 100 * 2 ** (2 * code[:, BANDS + 1])
        periodic = code[:, BANDS + 2]
        output = []
        for i in range(4):
            phase = self.phase + torch.arange(1, HOP + 1) * pitch[i] / RATE
            pulse = (
                phase.floor() > F.pad(phase[:-1], (1, 0), value=self.phase).floor()
            ).float()
            self.phase = phase[-1].item() % 1
            excitation = (
                pulse * (RATE / pitch[i]).sqrt() * periodic[i].sqrt()
                + torch.randn(HOP, generator=self.noise) * (1 - periodic[i]).sqrt()
            )
            filtered = (
                torch.fft.irfft(
                    torch.fft.rfft(excitation, n=FFT)
                    * torch.fft.rfft(impulse[i], n=FFT)
                )
                * levels[i]
            )
            filtered[: len(self.tail)] += self.tail
            self.tail = filtered[HOP:].clone()
            output.append(filtered[:HOP])
        return (torch.cat(output) * 32768).round().clamp(-32768, 32767).short()


class StreamingRenderer:
    def __init__(self, head, phones, progress):
        self.head, self.phones, self.progress = head, phones, progress
        self.synth = Synthesizer()
        self.active = False

    def __call__(self, unit, state):
        if not unit:
            if self.active:
                self.synth.reset()
            self.active = False
            return torch.zeros(FRAME, dtype=torch.int16)
        self.active = True
        codes = self.head(self.phones[unit], self.progress[unit], state.expand(4, -1))
        return self.synth.render(quantize(codes))
