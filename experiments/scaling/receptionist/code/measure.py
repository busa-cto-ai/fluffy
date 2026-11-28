"""Independently transcribe free-running audio and measure its prosody against aligned references."""

import re

import numpy as np

from .voice_text import DIGITS, number


def tokens(text):
    text = text.lower().replace("’", "'").replace("do not", "don't")
    text = re.sub(
        r"(?<![a-z])([ap])\.?\s*m\.?(?=\W|$)",
        lambda m: " ay em " if m[1] == "a" else " pee em ",
        text,
    )
    text = re.sub(
        r"\b([01]?\d|2[0-3])[:.]([0-5]\d)\b",
        lambda m: (
            " "
            + number(int(m[1]))
            + (
                (" oh " if 0 < int(m[2]) < 10 else " ") + number(int(m[2]))
                if int(m[2])
                else ""
            )
            + " "
        ),
        text,
    )

    def expand(m):
        value = m.group()
        if len(value) >= 3:
            return " ".join(DIGITS[int(c)] for c in value)
        return (
            number(int(value))
            if int(value) < 60
            else " ".join(DIGITS[int(c)] for c in value)
        )

    text = re.sub(r"\d+", expand, text)
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text)


def edits(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(
                min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (x != y))
            )
        previous = current
    return previous[-1]


def abstains(text):
    words = " ".join(tokens(text))
    return words in (
        "i don't know",
        "i am not sure",
        "i'm not sure",
        "i do not know",
        "i don't have that information",
    )


def acoustic(pcm, rate=24000):
    x = np.asarray(pcm, dtype=np.float64) / 32768.0
    starts = np.flatnonzero(abs(x) > 0.009)
    if not len(starts):
        return None
    ix, jx = starts[[0, -1]]
    x = x[ix : jx + 1]
    hop = rate // 100
    win = rate // 25
    f0 = []
    for start in range(0, max(1, len(x) - win + 1), hop):
        window = x[start : start + win]
        if len(window) < win or np.mean(window**2) < 1.0e-5:
            f0.append(np.nan)
            continue
        window = (window - window.mean()) * np.hanning(win)
        spectrum = np.fft.rfft(window, n=2 * win)
        corr = np.fft.irfft(spectrum * spectrum.conj())[:win]
        low, high = rate // 420, rate // 70
        peaks = (
            np.flatnonzero(
                (corr[low:high] > corr[low - 1 : high - 1])
                & (corr[low:high] >= corr[low + 1 : high + 1])
            )
            + low
        )
        if not len(peaks):
            f0.append(np.nan)
            continue
        p = peaks[np.argmax(corr[peaks])]
        if corr[p] <= 0.36 * corr[0]:
            f0.append(np.nan)
            continue
        good = peaks[corr[peaks] >= 0.88 * corr[p]]
        p = good[0]
        f0.append(rate / p)
    return (len(x) / rate, np.asarray(f0))


def prosody(pred, reference):
    a, b = acoustic(pred), acoustic(reference)
    if a is None or b is None:
        return {"voiced": False}

    def interpolate(series):
        good = np.flatnonzero(np.isfinite(series))
        if len(good) < 3:
            return None
        return np.interp(
            np.linspace(0, len(series) - 1, 50), good, np.log2(series[good])
        )

    p, r = interpolate(a[1]), interpolate(b[1])
    out = {"voiced": True, "duration_ratio": a[0] / b[0]}
    if p is not None and r is not None and min(p.std(), r.std()) > 1e-6:
        out.update(
            f0_contour_correlation=float(np.corrcoef(p, r)[0, 1]),
            median_f0_error_semitones=float(12 * np.median(p - r)),
            f0_range_ratio=float(
                np.ptp(np.percentile(p, [10, 90]))
                / max(0.01, np.ptp(np.percentile(r, [10, 90])))
            ),
        )
    return out
