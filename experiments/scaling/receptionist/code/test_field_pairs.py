import unittest
from collections import defaultdict

import torch

from .callers import AcousticPolicy
from .field_fit import FieldReadout
from .field_pairs import cases, scripts


class FieldPairTests(unittest.TestCase):
    def test_both_requests_receive_identical_books_and_four_distinct_answers(self):
        grouped = defaultdict(dict)
        for q, condition, book, ref in cases("development"):
            key = (q["site"], q["day"], q["speaker"], q["family"])
            self.assertNotIn((q["field"], condition), grouped[key])
            grouped[key][q["field"], condition] = (q, book, ref)
        self.assertEqual(len(grouped), 50)
        for pair in grouped.values():
            values = set()
            for condition in ("original", "revised"):
                left, right = (pair[field, condition] for field in (0, 1))
                self.assertEqual(
                    left[0]["text"].replace("opening", "closing"), right[0]["text"]
                )
                self.assertEqual(left[1].scope, right[1].scope)
                self.assertEqual(left[1].docs, right[1].docs)
                for _, book, ref in (left, right):
                    fact = ref["evidence"]
                    body = book.docs[ref["source"]]["sections"]["entry"]
                    self.assertEqual(body[slice(*fact["span"])], fact["value"])
                    values.add(fact["value"])
            self.assertEqual(len(values), 4)
            for field in (0, 1):
                self.assertFalse(pair[field, "empty"][1].docs)
                self.assertIsNone(pair[field, "empty"][2]["evidence"])

    def test_fit_arms_match_each_input_label_and_hold_out_development_voices(self):
        short, long, dev = (list(scripts(p)) for p in ("short", "long", "paired"))
        self.assertEqual(len(short), 180)
        self.assertEqual(len(dev), 100)
        for a, b in zip(short, long, strict=True):
            self.assertNotEqual(a["text"], b["text"])
            for k in ("speaker", "family", "site", "day", "field"):
                self.assertEqual(a[k], b[k])
        self.assertTrue(
            {r["speaker"] for r in short}.isdisjoint(r["speaker"] for r in dev)
        )
        self.assertTrue(
            {r["text"] for r in short + long}.isdisjoint(r["text"] for r in dev)
        )

    def test_install_reproduces_field_logits_without_changing_site_or_day(self):
        torch.manual_seed(12)
        policy = AcousticPolicy(width=16).eval()
        x, lengths = torch.randn(4, 20, 16), torch.tensor([20, 15, 9, 1])
        before = policy.readout(x, lengths)
        head = FieldReadout(policy)
        torch.testing.assert_close(before[2], head(x, lengths))
        with torch.no_grad():
            head.pool.weight.uniform_()
            head.head.weight.uniform_()
        head.install(policy)
        after = policy.readout(x, lengths)
        torch.testing.assert_close(after[0], before[0], atol=0, rtol=0)
        torch.testing.assert_close(after[1], before[1], atol=0, rtol=0)
        torch.testing.assert_close(after[2], head(x, lengths))


if __name__ == "__main__":
    unittest.main()
