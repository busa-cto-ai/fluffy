"""Publication races, trust boundary and transcript scoring regressions."""

import threading
import unittest
from types import SimpleNamespace

from .evaluate import transcript_fact
from .session import SuppliedBank


class GroundingTests(unittest.TestCase):
    def test_superseded_worker_and_withholding(self):
        started, release = threading.Event(), threading.Event()

        class Reader:
            def bank(self, texts):
                if texts == ("old",):
                    started.set()
                    if not release.wait(5):
                        raise RuntimeError("Test worker timed out")
                return SimpleNamespace(k=tuple(texts)) if texts else None

        notes = SuppliedBank(Reader())
        try:
            notes.supply(["old"])
            self.assertTrue(started.wait(5))
            revision = notes.supply(["new", "second"])
            self.assertIsNone(notes.poll())
            self.assertIsNone(notes.bank)
            release.set()
            notes.future.result(timeout=5)
            self.assertEqual(notes.poll()["revision"], revision)
            self.assertEqual(notes.bank.k, ("new", "second"))
            with self.assertRaises(ValueError):
                notes.supply(["a", "b", "oversize bank"])
            self.assertEqual(notes.bank.k, ("new", "second"))
            with self.assertRaises(ValueError):
                notes.supply(["é" * 129])
            revision = notes.supply([])
            self.assertIsNone(notes.bank)
            notes.future.result(timeout=5)
            self.assertEqual(notes.poll()["rows"], 0)
            self.assertEqual(notes.visible, revision)
        finally:
            release.set()
            notes.close()

    def test_fact_transcription(self):
        self.assertEqual(transcript_fact("The code is R four one zero seven"), "R-4107")
        self.assertEqual(transcript_fact("The code is R4017."), "R-4017")
        for t in (
            "Take the east or west entrance",
            "I do not know, maybe red",
            "Code R-9999",
            "Silence",
        ):
            self.assertIsNone(transcript_fact(t))
