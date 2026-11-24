import io
import json
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path

from .evaluate import FRAME, RATE, listening_copy, score, write


class ListeningCopy(unittest.TestCase):
    def test_only_edge_silence_is_removed(self):
        frames = 3 * RATE
        ticks = [15]
        start = ticks[0] * FRAME - RATE // 4
        end = (ticks[0] + 1) * FRAME + RATE // 2
        with tempfile.TemporaryDirectory() as tmp:
            source, dest = (Path(tmp) / name for name in ("source.wav", "copy.wav"))
            for activity, signal, interval in (
                (ticks, [15 * FRAME], [start, end]),
                (ticks, [start - 1, 15 * FRAME], [0, frames]),
                (ticks, [15 * FRAME, end], [0, frames]),
                ([], [], [0, frames]),
            ):
                with self.subTest(activity=activity, signal=signal):
                    samples = bytearray(2 * frames)
                    for index in signal:
                        samples[index * 2] = 1
                    with wave.open(str(source), "wb") as f:
                        f.setparams((1, 2, RATE, 0, "NONE", "PCM"))
                        f.writeframes(samples)
                    self.assertEqual(listening_copy(source, dest, activity), interval)
                    with wave.open(str(dest)) as f:
                        a, b = interval
                        self.assertEqual(f.getnframes(), b - a)
                        self.assertEqual(f.readframes(frames), samples[2 * a : 2 * b])


class SingleWordAnswer(unittest.TestCase):
    def test_exact_word_in_listener_form(self):
        case = {
            "clip": "clip-000",
            "expected": "red",
            "prompt_end_tick": 1,
            "voiced_ticks": [2],
            "frames": 3,
            "processing_over_period": 0,
            "deadline_misses": None,
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "blind").mkdir()
            write(
                out / "panel.json",
                {"split": "heldout", "checkpoint_sha256": None, "cases": [case]},
            )
            for text, expected in (
                ("“RED!”", 1),
                ("blue", 0),
                ("red 2", 0),
                ("red 蓝色", 0),
                ("red or blue", 0),
                ("r.e.d", 0),
            ):
                with self.subTest(text=text), redirect_stdout(io.StringIO()):
                    write(
                        out / "blind/reviews.json",
                        [
                            {
                                "clip": "clip-000",
                                "intelligible": True,
                                "transcript": text,
                            }
                        ],
                    )
                    score(out)
                    self.assertEqual(
                        json.loads((out / "scores.json").read_text())[
                            "correct_answers"
                        ],
                        expected,
                    )
