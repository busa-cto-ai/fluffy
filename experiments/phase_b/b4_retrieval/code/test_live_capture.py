import unittest
from unittest.mock import Mock

import numpy as np
import torch

from experiments.phase_b.b3_evidence.code.data import INTENTS
from src.codec import FRAME

from .live_capture import LiveSession, PlayoutGuard


class GuidedTurnTests(unittest.TestCase):
    def test_direct_color_and_removed_topic_use_spoken_abstention(self):
        for intent, route in [("light", -1), ("other", 1), ("access", 1)]:
            with self.subTest(intent=intent, route=route):
                session = LiveSession.__new__(LiveSession)
                engine = session.engine = Mock(device="cpu", temporal_route=True)
                scores = torch.full((1, len(INTENTS)), -10.0)
                scores[0, INTENTS.index(intent)] = 10
                engine.questions.readout.return_value = scores
                engine.route.return_value = torch.tensor(route)
                session.overflow, session.epoch = False, 4
                session.query = session.answer = session.memory = object()
                events = session.decide(torch.zeros(1, 12, 1024))
                self.assertEqual(events[-1], {"kind": "reply", "label": "unknown", "epoch": 5})
                engine.say_fact.assert_called_once_with("unknown")
                engine.reply.assert_not_called()
                self.assertIsNone(session.query)
                self.assertIsNone(session.memory)


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.guard = PlayoutGuard()
        self.rng = np.random.default_rng(17)
        self.speaker = self.rng.integers(-12000, 12000, FRAME * 9, dtype=np.int16)
        self.quiet = np.zeros(FRAME, dtype=np.int16)

    def test_delayed_echo_and_double_talk(self):
        for delay in [0, 1337, 3 * FRAME]:
            guard = PlayoutGuard()
            echo = np.pad(self.speaker, (delay, 0))[: len(self.speaker)] // 3
            for tick, (played, mic) in enumerate(
                zip(
                    self.speaker.reshape(-1, FRAME),
                    echo.reshape(-1, FRAME),
                    strict=True,
                )
            ):
                if tick >= 6:
                    mic = mic + self.rng.integers(-7000, 7000, FRAME, dtype=np.int16)
                self.assertEqual(guard.allow(mic, played, False), tick == 8)

    def test_click_and_soft_caller(self):
        played = self.speaker[:FRAME]
        click = self.quiet.copy()
        click[400:440] = 25000
        self.assertFalse(self.guard.allow(click, played, False))
        soft = self.rng.integers(-1300, 1300, FRAME, dtype=np.int16)
        self.assertEqual(
            [self.guard.allow(soft, played, False) for _ in range(7)],
            [False] * 6 + [True],
        )
        self.assertTrue(self.guard.allow(self.quiet, played, True))
        faint = self.rng.integers(-500, 500, FRAME, dtype=np.int16)
        idle = PlayoutGuard()
        self.assertFalse(idle.allow(faint, self.quiet, False))
        self.assertFalse(idle.allow(faint, self.quiet, False))
        self.assertFalse(idle.allow(self.quiet, self.quiet, False))
        self.assertEqual(
            [idle.allow(faint, self.quiet, False) for _ in range(3)],
            [False, False, True],
        )

    def test_loud_burst_during_a_pause_in_playback(self):
        burst = self.speaker[:FRAME]
        for frame in (burst, burst, self.quiet):
            self.assertFalse(self.guard.allow(frame, self.quiet, False, replying=True))

    def test_burst_with_fading_tail(self):
        for mic_level in (0.042, 0.025, 0.20, 0.20, 0.035, 0.024, 0.019):
            noise = self.rng.uniform(-1, 1, FRAME)
            noise *= 32768 * mic_level / np.sqrt(np.mean(noise**2))
            self.assertFalse(
                self.guard.allow(noise.astype(np.int16), self.speaker[:FRAME], False)
            )


if __name__ == "__main__":
    unittest.main()
