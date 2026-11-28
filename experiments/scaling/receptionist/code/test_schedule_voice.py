import unittest
from unittest.mock import Mock

import numpy as np
import torch

from .corpus import partition
from .schedule_voice_data import ANCHORS, pairs, script
from .schedule_voice_eval import score_words
from .schedule_voice_minutes import cases
from .schedule_voice_review import sustained
from .session import Receptionist
from .teacher import CLOCK_PHONES, phone_ids, vocabulary
from .voice_text import UNKNOWN, reply


class ScheduleVoiceTests(unittest.TestCase):
    def test_clock_grammar_covers_all_minutes_without_changing_known_words(self):
        # A stand-in for the five-minute lexicon, which already contains the
        # twelve hour names and the words for multiples of five.
        existing = {
            w: [1]
            for h in range(24)
            for m in range(0, 60, 5)
            for w in vocabulary(reply(0, f"{h:02}:{m:02}"))
        }
        existing.update({w: [1] for w in ("close", "zero")})
        for field in (0, 1):
            for h in range(24):
                for m in range(60):
                    ids = phone_ids(reply(field, f"{h:02}:{m:02}"), existing)
                    self.assertEqual((ids[0], ids[-1]), (0, 0))
        self.assertEqual(phone_ids("thirteen", {}), [0, *CLOCK_PHONES["thirteen"], 0])
        self.assertEqual(phone_ids("thirteen", {"thirteen": [7]}), [0, 7, 0])
        with self.assertRaises(KeyError):
            phone_ids("unlisted", {})

    def test_exploratory_minutes_have_matched_hours(self):
        rows = cases()
        self.assertEqual(len(rows), 48)
        for i in range(0, len(rows), 4):
            group = rows[i : i + 4]
            self.assertEqual(len({(a, b[:2]) for _, a, b in group}), 1)
            for label, a, b in group:
                self.assertEqual(int(b[-2:]) % 5 == 0, label == "grid")
                self.assertLess(a, b)

    def test_independent_clock_inventories(self):
        for split, count in (("train", 384), ("development", 48)):
            selection = pairs(split)
            self.assertEqual(len(set(selection)), count)
            self.assertEqual(len(set(map(script, selection))), count)
            for a, b in selection:
                self.assertLess(a, b)
                self.assertEqual(partition(a), split)
                self.assertEqual(partition(b), split)
        self.assertTrue(set(ANCHORS) <= set(pairs("development")))

    def test_whole_schedule_reaches_renderer_as_one_utterance(self):
        engine = object.__new__(Receptionist)
        clauses = [reply(0, "07:00"), reply(1, "18:05")]
        text = " ".join(clauses)
        engine.ground = Mock(side_effect=lambda *_: (text, {"spoken_clauses": clauses}))
        engine.speaker = Mock()
        engine.speaker.prepare.return_value = torch.zeros(1, 8, 2)
        legacy, _, trace = engine.plan(None, None, 0)
        self.assertEqual(legacy.shape[-1], 4)
        self.assertEqual(trace["schedule_rendering"], "clauses")
        self.assertEqual(
            [c.args[0] for c in engine.speaker.prepare.call_args_list], clauses
        )
        engine.speaker.prepare.reset_mock()
        engine.whole_schedule_voice = True
        whole, spoken, trace = engine.plan(None, None, 0)
        self.assertEqual(
            (spoken, trace["schedule_rendering"], whole.shape[-1]), (text, "whole", 2)
        )
        engine.speaker.prepare.assert_called_once_with(text)
        engine.ground = Mock(return_value=(UNKNOWN, {}))
        engine.speaker.prepare.reset_mock()
        engine.plan(None, None, 0)
        engine.speaker.prepare.assert_called_once_with(UNKNOWN)

    def test_ambiguous_minutes_and_missing_time(self):
        target = script(ANCHORS[0])
        self.assertTrue(
            score_words("We open at 7 a.m. We close at 6.05 p.m.", target)["exact"]
        )
        self.assertFalse(
            score_words("We open at 7 a.m. We close at 6 or 5 p.m.", target)["values"]
        )
        self.assertFalse(score_words("We close at 6:05 p.m.", target)["values"])
        self.assertFalse(score_words("", UNKNOWN)["values"])

    def test_isolated_onset_transient_stays_out_of_speech_timing(self):
        pcm = np.zeros(2400, dtype=np.int16)
        pcm[0] = 10000
        pcm[960:1920] = 700
        active, lo, hi = sustained(pcm)
        self.assertEqual((lo, hi), (960, 1920))
        self.assertTrue(np.all(active == 700))
