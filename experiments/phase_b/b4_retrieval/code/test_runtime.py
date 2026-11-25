"""Check authorization at each asynchronous publication boundary."""

import unittest
from types import SimpleNamespace

import torch

from .runtime import Retrieval, catalog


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
