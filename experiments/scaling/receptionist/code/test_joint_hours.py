import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from .joint_data import multi_service
from .joint_eval import reserved
from .joint_hours import HoursBank, HoursHead, HoursReader, mentions, restrict
from .range_reader import CLOCK
from .test_clock_ranges import EchoParent


class JointHoursTests(unittest.TestCase):
    def test_weekday_ranges_cover_unwritten_days(self):
        rows = mentions(
            "Fridays through Monday; weekdays; weekends; Tuesday; Saturdays"
        )
        self.assertEqual(
            [r[2] for r in rows], [{4, 5, 6, 0}, {0, 1, 2, 3, 4}, {5, 6}, {1}, {5}]
        )

    def test_all_pairs_include_null_reversed_and_full_list(self):
        width, n = 4, 4
        p = torch.zeros(1, n, 5, 2)
        p[0, :, 0, 0] = torch.tensor([-4.0, -3.0, -2.0, -1.0])
        p[0, :, 0, 1] = torch.tensor([8.0, 7.0, 5.0, 6.0])
        x = torch.zeros(1, n, width * 4 + 12)
        rel = torch.zeros(1, n, 5, 6)
        valid = torch.tensor([[True, True, True, False]])
        head = HoursHead(width, True)
        scores = head(x, rel, p, valid)
        self.assertEqual(scores.shape, (1, 5, 5, 5))
        # At initialization all eligible pairs exactly reproduce the independent prior.
        self.assertEqual(scores[0, 0].flatten().argmax().item(), 1)
        self.assertLess(scores[0, 0, 4, :].max(), -9000)
        self.assertLess(scores[0, 0, :, 4].max(), -9000)
        limited = restrict(
            scores, p.masked_fill(~valid[:, :, None, None], float("-inf"))
        )
        self.assertTrue(torch.isfinite(limited[0, 0, 0, 2]))
        self.assertTrue(torch.isneginf(limited[0, 0, 0, 3]))
        self.assertTrue(torch.isneginf(limited[0, 0, 1:, 1]).all())
        self.assertTrue(torch.isfinite(scores[0, 0, 2, 1]))
        self.assertTrue(torch.isfinite(scores[0, 0, 0, 0]))

    def test_single_published_pair_is_shared_by_both_field_requests(self):
        class Fixed(nn.Module):
            def forward(self, x, rel, prior, mask):
                s = x.new_zeros(1, 5, 4, 4)
                s[:, 1, 3, 1] = 10
                s[:, 3, 0, 2] = 10
                return s

        reader = HoursReader(EchoParent(), 4, True)
        reader.hours = Fixed()
        base = SimpleNamespace(use_ranges=True, x=torch.ones(1, 4))
        bank = HoursBank(base)
        body = "7am, 2pm, 3pm"
        spans = [
            {"span": list(m.span()), "value": m.group()} for m in CLOCK.finditer(body)
        ]
        inputs = (torch.zeros(3, 28), torch.zeros(3, 5, 6), torch.zeros(3, 5, 2), spans)
        day, field = torch.eye(5)[:, None, None], torch.eye(3)[:, None, None]
        with patch(
            __package__ + ".joint_hours.clock_inputs", return_value=inputs
        ) as fn:
            self.assertEqual(reader.extract(bank, day[1], field[1], body, []), spans[0])
            self.assertEqual(reader.extract(bank, day[1], field[0], body, []), spans[2])
            self.assertIsNone(reader.extract(bank, day[3], field[0], body, []))
            self.assertEqual(reader.extract(bank, day[3], field[1], body, []), spans[1])
            self.assertEqual(fn.call_count, 1)
            with self.assertRaises(ValueError):
                reader.extract(bank, day[1], field[0], "next", [])
            self.assertEqual(
                reader.extract(bank, day[1], field[2], body, []), "fallback"
            )
            reader.extract(HoursBank(base), day[1], field[0], body, [])
            self.assertEqual(fn.call_count, 2)

    def test_relabeling_moves_occurrences_even_when_values_repeat(self):
        rows = list(multi_service("test", 1))
        for body, gold in rows:
            spans = [(list(m.span()), m.group()) for m in CLOCK.finditer(body)]
            self.assertEqual(spans[0][1], spans[2][1])
            self.assertEqual(spans[1][1], spans[3][1])
            for target in filter(None, gold):
                self.assertEqual(body[slice(*target["span"])], target["value"])
        for index in [i for i, v in enumerate(rows[0][1]) if v]:
            self.assertEqual(rows[0][1][index]["value"], rows[1][1][index]["value"])
            self.assertNotEqual(rows[0][1][index]["span"], rows[1][1][index]["span"])

    def test_reserved_source_occurrences(self):
        rows = [r for r, _ in reserved()]
        self.assertEqual(len({r["document"] for r in rows}), 7)
        self.assertEqual(
            (len(rows), sum(r["span"] is not None for r in rows)), (20, 10)
        )
        for r in rows:
            if r["span"]:
                self.assertEqual(
                    r["body"][slice(*r["span"]["span"])], r["span"]["value"]
                )
