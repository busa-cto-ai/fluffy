import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from .evaluate import score, write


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
