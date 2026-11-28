import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from .range_reader import CLOCK
from .service_eval import fresh_panel
from .service_pairs import editions
from .service_reader import WIDTH, Entailment, Proposal, ServiceBank, ServiceReader
from .test_clock_ranges import EchoParent


class RankScore(nn.Module):
    def forward(self, x):
        return x[:, -1:] * 4 - 2


class ServiceTests(unittest.TestCase):
    def test_same_clocks_swap_service(self):
        for i in range(36):
            left, right = editions("test", i)
            body, gold, day = left
            other, revised, d = right
            self.assertEqual(d, day)
            self.assertEqual(
                [m.group() for m in CLOCK.finditer(body)],
                [m.group() for m in CLOCK.finditer(other)],
            )
            for b, g, _ in (left, right):
                for s in filter(None, g):
                    self.assertEqual(b[slice(*s["span"])], s["value"])
            self.assertIsNotNone(gold[2 * day])
            self.assertEqual(revised[2 * day] is None, i % 3 == 0)
            if i % 3:
                self.assertEqual(
                    revised[2 * d]["span"], list(list(CLOCK.finditer(other))[2].span())
                )

    def test_rerank_cache_veto_and_legacy(self):
        parent = EchoParent()
        reader = ServiceReader(parent, "context", 0)
        reader.support = RankScore()
        props = [
            Proposal(
                0,
                0,
                i,
                {"span": [pos, pos + 3], "value": "9am"},
                2 - i,
                torch.zeros(2 * WIDTH),
            )
            for i, pos in enumerate((0, 7))
        ]
        bank = ServiceBank(SimpleNamespace(use_ranges=True, x=torch.ones(1)))
        d, f = torch.eye(5)[0:1, None], torch.eye(3)[0:1, None]
        with patch(__package__ + ".service_reader.propose", return_value=props) as p:
            for _ in range(2):
                self.assertEqual(
                    reader.extract(bank, d, f, "9am or 9am", []), props[1].span
                )
            self.assertEqual(p.call_count, 1)
            fresh = ServiceBank(bank.base)
            reader.threshold = 3
            self.assertIsNone(reader.extract(fresh, d, f, "9am or 9am", []))
            self.assertEqual(
                reader.extract(bank, d, torch.eye(3)[2:3, None], "x", []), "fallback"
            )
            bank.body = "old passage"
            with self.assertRaises(ValueError):
                reader.extract(bank, d, f, "new passage", [])
        with patch(__package__ + ".service_reader.propose", return_value=[]):
            self.assertIsNone(
                reader.extract(ServiceBank(bank.base), d, f, "Closed", [])
            )

    def test_full_pair_abstains_beyond_limit(self):
        class TinyTokenizer:
            def __call__(self, *args, **kwargs):
                self.truncation = kwargs["truncation"]
                return SimpleNamespace(input_ids=torch.zeros(1, 5))

        verifier = Entailment.__new__(Entailment)
        nn.Module.__init__(verifier)
        verifier.tokenizer = TinyTokenizer()
        verifier.model = SimpleNamespace(
            config=SimpleNamespace(max_position_embeddings=4)
        )
        q = Proposal(0, 0, 0, {"span": [0, 3], "value": "9am"}, 1, torch.zeros(1))
        self.assertIsNone(verifier.encode("9am on Monday", [q], "cpu"))
        self.assertFalse(verifier.tokenizer.truncation)

    def test_fresh_panel_scopes_and_occurrences(self):
        rows = [r for r, pack in fresh_panel()]
        self.assertEqual((len(rows), len({r["document"] for r in rows})), (24, 8))
        self.assertEqual(sum(r["span"] is not None for r in rows), 14)
        for r in rows:
            if r["span"] is not None:
                self.assertEqual(
                    r["body"][slice(*r["span"]["span"])], r["span"]["value"]
                )
