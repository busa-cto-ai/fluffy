import unittest

import torch

from .corpus import DAYS, FIELDS, partition
from .default_rule_audio import fresh_books
from .default_rule_exceptions import cases
from .default_rule_fit import SentenceDecision, features, metrics
from .default_rules import document
from .evidence import SpanPolicy, collate


class DefaultRuleTests(unittest.TestCase):
    def test_paired_layouts_retain_values_and_editions_replace_them(self):
        for part, split in (("fit", "train"), ("development", "development")):
            for episode in range(32):
                edition_values = []
                for version in (1, 2):
                    layouts = []
                    for layout in ("default", "daily"):
                        _, _, body, spans = document(part, episode, version, layout)
                        self.assertEqual(
                            set(spans),
                            {
                                (d, f)
                                for d in range(len(DAYS))
                                for f in range(len(FIELDS))
                            },
                        )
                        for span in filter(None, spans.values()):
                            self.assertEqual(body[slice(*span["span"])], span["value"])
                            self.assertEqual(partition(span["value"]), split)
                        layouts.append([v and v["value"] for v in spans.values()])
                    self.assertEqual(layouts[0], layouts[1])
                    edition_values.append(set(filter(None, layouts[0])))
                self.assertTrue(edition_values[0].isdisjoint(edition_values[1]))

    def test_exception_deletion_preserves_the_conflicting_default(self):
        for d in range(len(DAYS)):
            for f in range(2):
                books = {name: (pack, ref) for name, pack, ref in cases(d, f)}
                base = books["default"][1]["span"]["value"]
                special = books["exception"][1]["span"]["value"]
                self.assertNotEqual(base, special)
                self.assertEqual(books["other-day"][1]["span"]["value"], base)
                partial, gold = books["deleted"]
                text = partial.docs[gold["source"]]["sections"]["entry"]
                self.assertIn(base, text)
                self.assertNotIn(special, text)
                self.assertIn(DAYS[d], text)
                self.assertIsNone(gold["span"])
                self.assertFalse(books["empty"][0].docs)
        for i in range(36):
            books = list(fresh_books(i))
            self.assertEqual(len({k["source"] for _, _, k in books if k["source"]}), 1)
            a, b, delete, _ = books
            for field in FIELDS[:2]:
                self.assertNotEqual(
                    a[2]["spans"][field]["value"], b[2]["spans"][field]["value"]
                )
            self.assertIsNone(delete[2]["spans"][FIELDS[i % 2]])
            other = FIELDS[1 - i % 2]
            self.assertEqual(
                delete[2]["spans"][other]["value"], a[2]["spans"][other]["value"]
            )

    def test_cached_decision_matches_live_reader_and_excludes_padding(self):
        torch.manual_seed(31)
        policy = SpanPolicy(12, width=16, applicability=True).eval()
        head = SentenceDecision(policy)
        rows = []
        for groups in ([0, 0, 1, 1, 2, 2], [0, 0]):
            rows.append(
                {
                    "x": torch.randn(len(groups), 12),
                    "g": torch.tensor(groups),
                    "labels": torch.tensor([[0, 0, 0]] * 15),
                    "family": "ordinary",
                }
            )
        bank = features(rows, policy, "cpu")
        self.assertFalse(bank[1][1, 1:].any())
        for i, row in enumerate(rows):
            x, g, _, d, f = collate([row], "cpu")
            actual = policy(policy.publish(x, g), d, f)[0]
            packed = head(bank[0][i : i + 1], bank[1][i : i + 1])
            torch.testing.assert_close(actual, packed[:, :, : actual.shape[-1]])
        self.assertEqual(metrics(head, bank, rows)["all"]["supported"], 30)


if __name__ == "__main__":
    unittest.main()
