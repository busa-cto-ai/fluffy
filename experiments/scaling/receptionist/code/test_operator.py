import unittest

import torch

from .evidence import SpanPolicy
from .inheritance_reader import InheritanceReader
from .listener_review import read
from .operator_crossed import editions
from .operator_data import DESIGN, handbook
from .operator_reader import OperatorHead, OperatorReader
from .operator_review import remap
from .operator_transfer import EXTRA, changed_words
from .ordinary_fields import OrdinaryFieldReader


class OperatorTests(unittest.TestCase):
    def test_crossed_replay_keeps_facts_fixed_for_all_twelve_pairings(self):
        row = {"site": 2, "day": 0, "field": 1, "speaker": "am_eric"}
        cases = list(editions(row, read(DESIGN), read(EXTRA)))
        by_pair = {}
        bodies = set()
        for pair, phrase, book, gold in cases:
            source = book.docs[gold["source"]]
            self.assertEqual(source["version"], gold["version"])
            body = source["sections"]["entry"]
            self.assertEqual(body.count(phrase), 1)
            bodies.add(body.replace(phrase, "INSTRUCTION"))
            if gold["span"]:
                span = gold["span"]
                self.assertEqual(body[slice(*span["span"])], span["value"])
            by_pair.setdefault(pair, []).append(bool(gold["span"]))
        self.assertEqual(len(cases), 48)
        self.assertEqual(len(bodies), 1)
        self.assertEqual(set(by_pair), {(v, m) for v in range(3) for m in range(4)})
        self.assertTrue(all(q == [True, False, False, True] for q in by_pair.values()))

    def test_editions_change_only_the_directive(self):
        cfg = read(DESIGN)
        extra = read(EXTRA)
        trained = {w for pair in cfg["fit_verbs"] for w in pair}
        reserved = {w for pair in extra["confirmation_verbs"] for w in pair}
        self.assertTrue(trained.isdisjoint(reserved))
        for i in range(30):
            rows = list(handbook("both", i, cfg))
            self.assertEqual([r["allow"] for r in rows], [1, 0, 0, 1, -1])
            for r in rows[:-1]:
                for key in ("modifier", "verb"):
                    self.assertEqual(r["body"][slice(*r[key + "_chars"])], r[key])
                sentences = r["body"].removesuffix(".").split(". ")
                del sentences[r["sentence"]]
                self.assertEqual(". ".join(sentences) + ".", rows[-1]["body"])
                self.assertEqual(r["value"], rows[-1]["value"])
        for a, b, word in (
            ("Take care never to", "Take care to", "never"),
            ("Take care to", "Take care never to", "care"),
            ("It is compulsory to", "It is impermissible to", "compulsory"),
        ):
            self.assertEqual(a[slice(*changed_words(a, b))], word)

    def test_probabilities_compose_and_ignore_padding(self):
        h = OperatorHead(8, "factored").eval()
        x = torch.randn(2, 5, 8)
        g = torch.tensor([[0, 0, 1, 1, -1], [0, 1, 1, -1, -1]])
        where = torch.tensor([0, 1])
        loc, a, combined, logits = h(x, g, sentence=where)
        self.assertTrue((a.softmax(-1).sum(-1) > 0.999).all())
        self.assertTrue((a.softmax(-1) * (g != where[:, None])[:, None]).eq(0).all())
        prob = logits.softmax(-1)
        expected = (prob[:, 0] * prob[:, 1]).sum(-1)
        torch.testing.assert_close(combined.exp()[:, 1], expected)
        torch.testing.assert_close(combined.exp().sum(-1), torch.ones(2))
        x[g < 0] += 100
        new_loc, _, new, _ = h(x, g, sentence=where)
        torch.testing.assert_close(new_loc, loc)
        torch.testing.assert_close(new, combined)

    def test_readout_fallback_export_and_soft_fields(self):
        x = torch.randn(1, 6, 8)
        g = torch.tensor([[0, 0, 1, 1, 1, -1]])
        model = OrdinaryFieldReader(8, "factored").eval()
        with torch.no_grad():
            model.ordinary.gate[-1].weight.zero_()
            model.ordinary.gate[-1].bias.fill_(-20)
            model.operator.locate.weight.zero_()
            model.operator.locate.bias.fill_(-20)
        restored = SpanPolicy.from_bundle(
            {
                "inputs": 8,
                "operator_head": "factored",
                "ordinary_fields": True,
                "weights": model.state_dict(),
            }
        ).eval()
        day = torch.full((1, 1, 5), 0.2)
        field = torch.tensor([[[0.5, 0.3, 0.2]]])
        old = InheritanceReader.publish(restored, x, g)
        base = OperatorReader.forward(restored, old, day, field)
        result = restored(restored.publish(x, g), day, field)
        for actual, expected in zip(result, base, strict=True):
            torch.testing.assert_close(actual, expected)
        with torch.no_grad():
            restored.ordinary.gate[-1].bias.fill_(20)
        bank = restored.publish(x, g)
        _, first, last = restored(bank, day, field)
        torch.testing.assert_close(first, field @ bank[-3])
        torch.testing.assert_close(last, field @ bank[-2])
        self.assertLess(first[0, 0, -1].item(), -1000)
        self.assertLess(last[0, 0, -1].item(), -1000)

    def test_clock_control_preserves_offsets_and_deletions(self):
        r = {
            "body": "09:00 / room 386 / 15:00 archived",
            "offsets": [(0, 5), (13, 16)],
            "labels": torch.tensor([[0, 0, 0], [-1, -1, -1], [0, 1, 1]]),
        }
        text, gold = remap(r, ["13:20", "14:20"])
        self.assertEqual(text, "13:20 / room 386 / 15:00 archived")
        for d in range(5):
            self.assertIsNone(gold[d, 1])
            for f in (0, 2):
                span = gold[d, f]
                self.assertEqual(text[slice(*span["span"])], span["value"])


if __name__ == "__main__":
    unittest.main()
