import unittest

import torch

from .authority_attention_calls import handbook, score
from .authority_attention_data import design, notices
from .authority_attention_eval import paragraphs
from .binding_reader import BindingHead
from .corpus import FIELDS, partition
from .scope_reader import sentence_means


class AuthorityAttentionTest(unittest.TestCase):
    def test_zero_query_matches_mean_for_padded_and_absent_sentence_groups(self):
        torch.manual_seed(72)
        x = torch.randn(2, 6, 8, requires_grad=True)
        g = torch.tensor([[0, 0, 1, 1, 1, -1], [0, 0, 0, -1, -1, -1]])
        member = g[:, None, :] == torch.arange(2)[None, :, None]
        head = BindingHead(8, token_authority=True)
        means, valid = sentence_means(x, g)
        pooled = head.pool_authority(x, member)
        torch.testing.assert_close(pooled, means)
        self.assertTrue(
            torch.equal(
                head.route(means, valid)[1],
                head.route(means, valid, authority=pooled)[1],
            )
        )
        head.status(pooled).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(head.token_query.weight.grad).all())
        self.assertGreater(head.token_query.weight.grad.abs().sum().item(), 0.0)
        self.assertEqual(x.grad[g == -1].abs().sum().item(), 0.0)

    def test_weighting_respects_sentence_boundaries(self):
        head = BindingHead(2, token_authority=True)
        with torch.no_grad():
            head.token_query.weight.copy_(torch.tensor([[1.0, 0.0]]))
        x = torch.tensor([[[0.0, 0.0], [5.0, 1.0], [100.0, 99.0]]])
        g = torch.tensor([[0, 0, 1]])
        pooled = head.pool_authority(x, g[:, None] == torch.arange(2)[None, :, None])
        self.assertGreater(pooled[0, 0, 0].item(), 4.9)
        torch.testing.assert_close(pooled[0, 1], x[0, 2])

    def test_same_facts_and_four_target_polarities(self):
        cfg = design()
        training = {s for f in cfg["train_decisions"] for pair in f for s in pair}
        held = {s for f in cfg["development_decisions"] for pair in f for s in pair}
        self.assertTrue(training.isdisjoint(held))
        for split, key in (
            ("train", "train_start"),
            ("development", "development_start"),
        ):
            base = list(notices(split, cfg[key], "plain"))
            comp = list(notices(split, cfg[key], "composed"))
            self.assertEqual(len({r["body"] for r in comp}), 4)
            for a, b in zip(base, comp, strict=True):
                self.assertEqual(a["order"], b["order"])
                self.assertEqual(a["current"], b["current"])
                for sa, sb in zip(a["gold"], b["gold"], strict=True):
                    if sa is None:
                        self.assertIsNone(sb)
                    else:
                        self.assertEqual(sa["value"], sb["value"])
                        self.assertEqual(partition(sa["value"]), split)
                        self.assertEqual(b["body"][slice(*sb["span"])], sa["value"])
            target = comp[0]["target"]
            self.assertEqual(
                [r["current"][target] for r in comp], [True, False, True, False]
            )
            lines = [r["body"][:-1].split(". ") for r in comp]
            for j, f in enumerate(comp[0]["order"]):
                self.assertEqual(len({v[j] for v in lines}), 4 if f == target else 1)

    def test_prose_withdrawal_preserves_literal_and_empty_has_no_source(self):
        book = design()["spoken_start"]
        a, b = paragraphs(book)
        f = a["target"]
        v = a["gold"][f]["value"]
        self.assertIsNone(b["gold"][f])
        self.assertIn(v, b["body"])
        first, second, empty = handbook("paragraphs", book)
        self.assertEqual(first[2]["source"], second[2]["source"])
        self.assertNotEqual(first[2]["version"], second[2]["version"])
        self.assertIsNone(second[2]["spans"][FIELDS[f]])
        self.assertFalse(empty[1].docs)
        self.assertFalse(score("hours", empty[2], [], "I don't know.")["joint"])


if __name__ == "__main__":
    unittest.main()
