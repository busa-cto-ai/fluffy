"""Align known training weekdays to their recorded waveform and its streaming frames."""

import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from src.admission import file_hash
from src.codec import FRAME

from .admission import verify_rows
from .corpus import DAYS, ROOT, WORK, write_json
from .listener_review import read
from .teacher import aligned_voice
from .voice import read_pcm
from .weekday_speakers import SPLITS
from .weekday_states import turns

DESIGN = ROOT / "data/weekday-localization.json"


def envelope(x):
    width = 120
    blocks = np.pad(x, (0, -len(x) % width)).astype(np.float64).reshape(-1, width)
    return np.sqrt(np.square(blocks).mean(1))


def align(run):
    cfg = read(DESIGN)
    split = SPLITS["fit"]
    root = WORK / "callers" / split
    all_rows = read(root / "manifest.json")
    verify_rows(split, "input", all_rows)
    rows = [r for r in all_rows if "varied" in r["arms"]]
    dest = run / "training-word-times.json"
    if dest.exists():
        prior = read(dest)
        if (
            prior["manifest"] != file_hash(root / "manifest.json")
            or prior["teacher"] != file_hash(WORK / "teacher/aligned.onnx")
            or prior["design"] != file_hash(DESIGN)
            or prior["builder"] != file_hash(Path(__file__))
            or [(r["id"], r["wav"]) for r in prior["rows"]]
            != [(r["id"], r["sha256"]) for r in rows]
        ):
            raise ValueError(
                "Existing training timing labels have different provenance"
            )
        return
    session, teacher = aligned_voice(3)
    styles = {
        voice: teacher.get_voice_style(voice)
        for voice in sorted({r["speaker"] for r in rows})
    }
    tokenizer = teacher.tokenizer
    names = {d: tokenizer.phonemize(d, "en-us") for d in DAYS}
    spelling = {}
    for r in rows:
        text = r["text"]
        if text in spelling:
            continue
        phonemes = tokenizer.phonemize(text, "en-us")
        word = names[DAYS[r["day"]]]
        if phonemes.count(word) != 1:
            raise ValueError("Weekday needs one unambiguous pronunciation")
        before, after = phonemes.split(word)
        ids = list(tokenizer.tokenize(phonemes))
        a = len(tokenizer.tokenize(before))
        b = a + len(tokenizer.tokenize(word))
        if ids[a:b] != list(tokenizer.tokenize(word)) or ids[b:] != list(
            tokenizer.tokenize(after)
        ):
            raise ValueError("Weekday phoneme indices disagree with the full sentence")
        spelling[text] = (ids, a + 1, b + 1)

    def locate(r):
        ids, a, b = spelling[r["text"]]
        raw, durations = session.run(
            None,
            {
                "tokens": np.array([[0, *ids, 0]], dtype=np.int64),
                "speed": np.ones(1, dtype=np.float32),
                "style": styles[r["speaker"]][len(ids)],
            },
        )
        durations = durations.flatten()
        pcm = np.rint(np.clip(raw.flatten(), -1, 1) * 32767).astype("<i2")
        if len(pcm) != 600 * int(durations.sum()) or len(durations) != len(ids) + 2:
            raise ValueError("Phoneme clock disagrees with the synthesized waveform")
        active = np.flatnonzero(np.abs(pcm.astype(np.int32)) > 70)
        cut = max(0, int(active[0]) - 320)
        reconstructed = np.pad(pcm[cut : active[-1] + 321], (3840, 12000))
        seen = read_pcm(root / r["wav"])
        ref, actual = envelope(reconstructed), envelope(seen)

        # Compare 5 ms RMS envelopes across a bounded shift. Retain the lag as
        # an explicit correction from the recreated teacher to the admitted WAV.
        def agreement(lag):
            i, j = max(0, -lag), max(0, lag)
            n = min(len(ref) - i, len(actual) - j)
            return float(np.corrcoef(ref[i : i + n], actual[j : j + n])[0, 1])

        corr, lag = max((agreement(i), i) for i in range(-8, 9))
        if corr < cfg["minimum_envelope_correlation"] or abs(lag) == 8:
            raise ValueError(f"Teacher did not align to {r['id']}: {corr:.4f}, {lag}")
        shift = 3840 - cut + 120 * lag
        lo, hi = [600 * int(durations[:idx].sum()) + shift for idx in (a, b)]
        frames = np.pad(seen, (0, -len(seen) % FRAME)).reshape(-1, FRAME)
        spans = turns(frames)
        start, end = spans[-1]
        left = max(0, lo // FRAME - start)
        right = min(
            end - start, (hi + FRAME - 1) // FRAME + cfg["trailing_frames"] - start
        )
        if not 0 <= lo < hi <= len(seen):
            raise ValueError("The teacher's weekday extends outside the admitted WAV")
        visible = start * FRAME <= lo and hi <= end * FRAME
        if visible and not 0 <= left < right <= end - start:
            raise ValueError("Cannot map the visible weekday into codec frames")
        return {
            "id": r["id"],
            "wav": r["sha256"],
            "sample_bounds": [lo, hi],
            "frame_bounds": [left, right] if visible else None,
            "detected_turns": len(spans),
            "frames": end - start,
            "envelope_correlation": corr,
            "reconstruction_lag_samples": 120 * lag,
        }

    with ThreadPoolExecutor(max_workers=3) as pool:
        aligned = list(pool.map(locate, rows))
    staging = dest.with_suffix(".partial")
    write_json(
        staging,
        {
            "rows": aligned,
            "design": file_hash(DESIGN),
            "manifest": file_hash(root / "manifest.json"),
            "teacher": file_hash(WORK / "teacher/aligned.onnx"),
            "builder": file_hash(Path(__file__)),
        },
    )

    staging.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    run = p.parse_args().run
    run.mkdir(exist_ok=True, parents=True)
    with (run / "alignment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        align(run)
