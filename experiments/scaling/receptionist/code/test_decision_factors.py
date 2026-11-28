import unittest

import torch

from .decision_calls import trials
from .decision_cases import written_cases
from .decision_factors_fit import lookup
from .decision_reader import DecisionBindingHead, result_log_probs


class DecisionTests(unittest.TestCase):
    def test_truth_table_and_probability(self):
        extremes = torch.tensor(
            [[-100.0, -100.0], [-100.0, 100.0], [100.0, -100.0], [100.0, 100.0]]
        )
        logits = result_log_probs(extremes)
        self.assertEqual(logits.argmax(-1).tolist(), [0, 1, 1, 0])
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.allclose(logits.exp().sum(-1), torch.ones(4)))
        self.assertTrue(
            torch.allclose(
                result_log_probs(torch.zeros(1, 2)).exp(), torch.full((1, 2), 0.5)
            )
        )

    def test_factor_pool_masks_and_ordinary_fallback(self):
        head = DecisionBindingHead(6)
        x = torch.randn(2, 5, 6)
        groups = torch.tensor([[0, 0, 1, 1, -1], [1, 1, -1, -1, -1]])
        mask = groups[:, None] == torch.arange(3)[None, :, None]
        y = x.clone()
        y[groups == -1] = 1000
        with torch.no_grad():
            head.decision.gate.weight.zero_()
            head.decision.gate.bias.fill_(-5)
        a, b = (head.pool_authority(v, mask) for v in (x, y))
        self.assertTrue(torch.allclose(a, b))
        self.assertTrue(torch.isfinite(a).all())
        self.assertTrue(
            torch.allclose(
                head.status(a),
                torch.nn.functional.linear(
                    a[:, :, :6], head.status.weight, head.status.bias
                ),
            )
        )

    def test_no_factor_labels_reused_by_phrase_and_balanced_grid(self):
        self.assertTrue(lookup("train").keys().isdisjoint(lookup("development")))
        rows = list(written_cases())
        self.assertEqual(len(rows), 384)
        self.assertEqual(
            len({(r["target"], *r["wording"], *r["factors"]) for r in rows}), 384
        )
        for row in rows:
            f = row["target"]
            self.assertEqual(
                row["factors"][0] == row["factors"][1], row["gold"][f] is not None
            )
            for s in filter(None, row["gold"]):
                self.assertEqual(row["body"][slice(*s["span"])], s["value"])

    def test_revisions_keep_other_sources_and_change_value(self):
        for panel in ("decisions", "recombined"):
            rows = list(trials(panel, 1, 2, 0))
            _, first, r = rows[0]
            source = r["source"]
            for _, pack, ref in rows[:-1]:
                self.assertEqual(ref["source"], source)
                self.assertEqual(pack.docs[source]["version"], ref["version"])
                self.assertTrue(
                    all(first.docs[k] == v for k, v in pack.docs.items() if k != source)
                )
            spans = [r["spans"]["closing"] for _, _, r in rows]
            self.assertEqual(
                [s is not None for s in spans], [True, False, False, True, True, False]
            )
            self.assertEqual(spans[0]["value"], spans[3]["value"])
            self.assertNotEqual(spans[0]["value"], spans[4]["value"])
            self.assertFalse(rows[-1][1].docs)


if __name__ == "__main__":
    unittest.main()
