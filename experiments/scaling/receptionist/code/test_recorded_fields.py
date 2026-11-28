import unittest
from unittest.mock import Mock

import torch

from .dispatch_data import FRESH, HARPER, SOCIAL, SPOKEN
from .listener_review import read
from .recorded_fields import editions, outcome
from .schedule_gate import ScheduleSession
from .voice_text import UNKNOWN, reply


class RecordedFieldTests(unittest.TestCase):
    def test_revisions_and_independent_field_answers(self):
        current, revised, no_open, no_close, empty = list(editions(12000, 0))
        self.assertEqual(
            len({e[2]["version"] for e in (current, revised, no_open, no_close)}), 4
        )
        for field in ("opening", "closing"):
            self.assertNotEqual(
                current[2]["spans"][field]["value"], revised[2]["spans"][field]["value"]
            )
        self.assertIsNone(empty[2]["source"])
        for edition, withdrawn, available in (
            (no_open, "opening", "closing"),
            (no_close, "closing", "opening"),
        ):
            _, pack, gold = edition
            body = pack.docs[gold["source"]]["sections"]["entry"]
            self.assertIsNone(gold["spans"][withdrawn])
            kept = gold["spans"][available]
            a, b = kept["span"]
            self.assertEqual(body[a:b], kept["value"])
            event = {
                "kind": "grounded",
                "field": available,
                "source": gold["source"],
                "version": gold["version"],
                "evidence": kept,
            }
            answer = reply(int(available == "closing"), kept["value"])
            self.assertTrue(outcome(available, gold, answer, [event])["joint"])
            self.assertFalse(outcome(available, gold, UNKNOWN, [event])["joint"])
            bundle = dict(event, field="hours", field_evidence=gold["spans"])
            self.assertTrue(outcome("hours", gold, UNKNOWN, [bundle])["joint"])
            self.assertFalse(outcome("hours", gold, answer, [bundle])["joint"])

    def test_distinct_clock_transcriptions(self):
        _, _, gold = next(editions(12000, 0))
        event = {
            "kind": "grounded",
            "field": "hours",
            "source": gold["source"],
            "version": gold["version"],
            "field_evidence": gold["spans"],
        }
        self.assertTrue(
            outcome("hours", gold, "We open at 7 a.m. We close at 6.05 p.m.", [event])[
                "joint"
            ]
        )
        self.assertFalse(
            outcome(
                "hours", gold, "We open at 7 a.m. We close at 6 or 5 p.m.", [event]
            )["joint"]
        )

    def test_training_callers_disjoint_from_development(self):
        fit = read(SPOKEN)["rows"]
        held = [
            r for manifest in (HARPER, FRESH, SOCIAL) for r in read(manifest)["rows"]
        ]
        for key in ("speaker", "wav_sha256"):
            self.assertTrue({r[key] for r in fit}.isdisjoint({r[key] for r in held}))

    def test_schedule_action_withholds_or_submits_once(self):
        session = object.__new__(ScheduleSession)
        session.engine = Mock(schedule_threshold=0.0)
        session.catalog = Mock()
        session.worker = Mock()
        session.pending = old = Mock()
        session.revision, session.tick, session.pause_grace_ticks = 1, 10, 2
        seq = torch.zeros(1, 3, 192)
        session.engine.schedule_gate.side_effect = (
            torch.tensor(-1.0),
            torch.tensor(2.0),
        )
        self.assertEqual(session.decide(seq)[0]["kind"], "lookup_skipped")
        old.cancel.assert_called_once_with()
        self.assertIsNone(session.pending)
        session.engine.slots.assert_not_called()
        session.worker.submit.assert_not_called()
        (event,) = session.decide(seq)
        self.assertEqual((event["kind"], event["schedule_margin"]), ("lookup", 2.0))
        session.engine.slots.assert_called_once_with(seq)
        session.worker.submit.assert_called_once_with(
            session.engine.plan,
            session.catalog.pack,
            session.engine.slots.return_value,
            10,
        )
