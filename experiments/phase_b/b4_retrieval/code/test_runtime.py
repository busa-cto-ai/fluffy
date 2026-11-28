"""Check authorization at each asynchronous publication boundary."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from .runtime import Retrieval, catalog
from .live_capture import LiveSession


class PublicationTest(unittest.TestCase):
    def setUp(self):
        policy = SimpleNamespace(
            decoder=lambda state, cap: ("office hours", None),
            choose=lambda state, encoder, rows: next(
                i for i, row in enumerate(rows) if row.source == "h17"
            ),
        )
        reader = SimpleNamespace(
            encoder=None, bank=lambda records: SimpleNamespace(k=[1])
        )
        self.tools = Retrieval(SimpleNamespace(policy=policy, reader=reader))
        self.addCleanup(self.tools.close)
        self.tools.start(torch.zeros(1, 6), 0)

    def advance(self, tick):
        self.tools.future.result(timeout=5)
        return self.tools.poll(tick)

    def test_source_replaced_while_reading(self):
        self.advance(1)
        self.advance(2)
        self.tools.ledger.replace_pack(catalog("alternate"))
        self.assertEqual(self.advance(3)[0]["kind"], "tool_failure")
        self.assertIsNone(self.tools.bank)
        self.assertFalse(self.tools.ledger.scene.working)

    def test_source_replaced_during_encoding(self):
        self.advance(1)
        self.advance(2)
        self.assertEqual(self.advance(3)[0]["kind"], "accepted")
        self.tools.ledger.replace_pack(catalog("alternate"))
        self.assertEqual(self.advance(4)[0]["kind"], "tool_failure")
        self.assertIsNone(self.tools.bank)
        self.assertFalse(self.tools.ledger.scene.working)

    def test_timeout_drops_even_completed_unpublished_result(self):
        self.tools.future.result(timeout=5)
        self.assertEqual(self.tools.poll(41)[0]["reason"], "timeout")
        self.assertIsNone(self.tools.bank)
        self.assertFalse(self.tools.ledger.pending)
        self.assertEqual(self.tools.poll(42), [])

    def test_switch_discards_unpublished_encoding_and_previous_answer(self):
        for tick in range(1, 4):
            self.advance(tick)
        self.tools.future.result(timeout=5)
        session = LiveSession.__new__(LiveSession)
        session.engine, session.tools = self.tools.engine, self.tools
        session.notes = SimpleNamespace(bank=object(), visible=1)
        session.query = session.answer = session.memory = object()
        stream = session.stream = Mock()
        session.tick, session.epoch = 4, 7
        event = session.select_handbook("alternate")
        self.addCleanup(lambda: session.tools.close())
        self.assertEqual(event["invalidate_epoch"], 8)
        stream.close.assert_called_once()
        self.assertIsNone(session.stream)
        self.assertIsNone(session.notes.bank)
        self.assertEqual((session.query, session.answer, session.memory), (None,) * 3)
        self.assertFalse(any(session.tools.ledger.scene.tables))
        self.assertFalse(self.tools.ledger.pending)
        self.assertEqual(self.tools.poll(5), [])
        self.assertEqual(session.tools.poll(5), [])
        self.assertIsNone(session.tools.bank)
        for profile, sources in [("alternate", 3), ("empty", 0), ("standard", 3)]:
            session.select_handbook(profile)
            docs = session.tools.ledger.pack.docs
            self.assertEqual(len(docs), sources)
            self.assertTrue(set(docs) <= {"h17", "d93", "x74"})
