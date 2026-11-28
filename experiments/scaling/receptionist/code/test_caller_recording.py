import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from .caller_recording import RATE, submit


class CallerIntakeTests(unittest.TestCase):
    def test_save_preserves_tail_and_retries(self):
        source = (np.arange(RATE, dtype=np.int32) % 400 - 200).astype("<i2").tobytes()
        person = "0123456789abcdef"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = submit(root, person, "first", source)
            self.assertEqual(first, submit(root, person, "first", source))
            with wave.open(str(root / person / "first" / "caller.wav")) as w:
                self.assertEqual(w.getframerate(), RATE)
                self.assertEqual(
                    w.readframes(w.getnframes()), bytes(7680) + source + bytes(24000)
                )
            with self.assertRaises(FileExistsError):
                submit(root, person, "first", source[::-1])
            for who, task, data in (
                ("../", "first", source),
                (person, "missing", source),
                (person, "last", b"\x00"),
                (person, "last", bytes(len(source))),
            ):
                with self.assertRaises(ValueError):
                    submit(root, who, task, data)
