"""Matched intonation sampling and differentiable late-voicing supervision for the acoustic renderer."""

import json

import torch

from src.admission import file_hash
from src.codec import FRAME

from .corpus import ROOT


def training_pairs(rows, contrasts, target):
    """Resolve the two actual train samples for each statement/question contrast."""
    spec = json.loads((ROOT / "results/intonation-targets.json").read_text())["splits"][
        "train-intonation"
    ]
    if (
        file_hash(contrasts) != spec["trace_sha256"]
        or file_hash(target) != spec["target_sha256"]
    ):
        raise ValueError(
            "Intonation controls do not match the admitted training features"
        )
    traces = json.loads(contrasts.read_text())
    indexed = {r["text"]: r for r in rows}
    pairs = [(indexed[r["words"] + "."], indexed[r["words"] + "?"]) for r in traces]
    qualified = [p for p, r in zip(pairs, traces, strict=True) if r["qualified"]]
    if (len(indexed), len(pairs), len(qualified)) != (
        2 * spec["pairs"],
        spec["pairs"],
        spec["qualified"],
    ):
        raise ValueError("Incomplete training pair inventory")
    return pairs, qualified


def terminal_periodicity(signal, reference, nframes):
    """Compare normalized autocorrelation at speech pitch lags on known voiced target windows."""
    win, hop, low, high = 960, 240, 24000 // 420, 24000 // 70
    taper = torch.hann_window(win, periodic=False, device=signal.device)

    def lags(wave):
        frames = wave.unfold(-1, win, hop)
        spec = torch.fft.rfft((frames - frames.mean(-1, keepdim=True)) * taper, n=2048)
        corr = torch.fft.irfft(spec.abs().square(), n=2048)
        return corr[..., low : high + 1] / corr[..., :1].clamp_min(
            1e-5
        ), frames.square().mean(-1)

    truth, energy = lags(reference)
    ends = win + hop * torch.arange(truth.size(1), device=signal.device)
    voiced = (
        (ends <= nframes[:, None] * FRAME) & (energy > 1e-5) & (truth.amax(-1) > 0.36)
    )
    remaining = voiced.flip((1,)).long().cumsum(1).flip((1,))
    mask = voiced & (remaining <= 32)
    estimated, _ = lags(signal)
    error = (estimated - truth).abs().mean(-1)
    return ((error * mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()
