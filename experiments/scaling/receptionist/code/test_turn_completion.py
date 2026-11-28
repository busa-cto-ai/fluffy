import unittest
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import torch

from src.codec import FRAME

from .callers import AcousticPolicy
from .retrieval import catalogue
from .session import Session
from .turn_completion import boundary_features


class TurnCompletionTest(unittest.TestCase):
    def test_summaries_exclude_every_quiet_frame(self):
        listener = AcousticPolicy(16).eval()
        a = torch.randn(1, 12, 1024)
        b = a.clone()
        b[:, -4:] += 100
        torch.testing.assert_close(
            boundary_features(listener, a),
            boundary_features(listener, b),
            rtol=0,
            atol=0,
        )

    def test_hold_then_commit_uses_one_continuous_prefix(self):
        decisions = iter((False, True))
        sizes = []

        def classify(_, seq):
            sizes.append(seq.size(1))
            return next(decisions)

        engine = SimpleNamespace(
            input=SimpleNamespace(
                model=SimpleNamespace(streaming=lambda _: nullcontext())
            ),
            listener=None,
            completion=SimpleNamespace(complete=classify),
        )
        scene = Session(engine, catalogue("development", 0, 1)[0])
        lengths = []

        def record(seq):
            lengths.append(seq.size(1))
            return [{"kind": "lookup"}]

        scene.decide = record
        events = []
        try:
            for level in [2000] * 4 + [0] * 5 + [2000] * 2 + [0] * 8:
                events.extend(
                    scene.step_features(
                        np.full(FRAME, level, dtype="<i2"), torch.zeros(1)
                    )[2]
                )
        finally:
            scene.close()
        self.assertEqual(sizes, [8, 15])
        self.assertEqual(lengths, [15])
        self.assertEqual(
            [
                (e["tick"], e["commit"])
                for e in events
                if e["kind"] == "turn_completion"
            ],
            [(7, False), (14, True)],
        )
        self.assertEqual([e["tick"] for e in events if e["kind"] == "lookup"], [14])

    def test_bounded_wait_decides_once_and_trims_trailing_quiet(self):
        engine = SimpleNamespace(
            input=SimpleNamespace(
                model=SimpleNamespace(streaming=lambda _: nullcontext())
            ),
            listener=None,
            completion=SimpleNamespace(complete=lambda *_: False),
        )
        pack = catalogue("development", 0, 1)[0]
        with self.assertRaises(ValueError):
            Session(engine, pack, endpoint_grace_ticks=2)
        scene = Session(engine, pack)
        lengths = []
        scene.decide = lambda seq: lengths.append(seq.size(1)) or [{"kind": "lookup"}]
        ev = []
        try:
            for level in [2000] * 3 + [0] * 12:
                ev.extend(
                    scene.step_features(
                        np.full(FRAME, level, dtype="<i2"), torch.zeros(1)
                    )[2]
                )
        finally:
            scene.close()
        self.assertEqual(lengths, [7])
        self.assertEqual([e["tick"] for e in ev if e["kind"] == "lookup"], [8])
