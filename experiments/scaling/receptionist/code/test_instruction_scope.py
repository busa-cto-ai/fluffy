import unittest
from collections import Counter
from copy import deepcopy

import torch

from .evidence import SpanPolicy
from .field_authority import DESIGN as AUTHORITY
from .field_authority import editions as field_editions
from .field_wording import rewrite
from .instruction_scope import DESIGN, editions, vocab
from .listener_review import read
from .scope_audio import cases
from .scope_reader import ScopedReader, sentence_means
from .scope_support import SupportedReader
from .scope_support_review import profiles


class InstructionScopeTests(unittest.TestCase):
    def test_revisions_swap_only_the_status_and_bind_the_live_occurrence(self):
        cfg = read(DESIGN)
        for i in range(18):
            a, b, neither, explicit = editions("confirmation", i, cfg, vocab())
            self.assertEqual(Counter(a["body"].split()), Counter(b["body"].split()))
            self.assertNotEqual(a["sentence"], b["sentence"])
            self.assertNotEqual(a["allow"], b["allow"])
            self.assertIsNone(neither["gold"])
            v = explicit["gold"]
            self.assertEqual(explicit["body"].count(v["value"]), 2)
            self.assertEqual(explicit["body"][slice(*v["span"])], v["value"])
            self.assertIn(
                "exception: ", explicit["body"][: v["span"][0]].split(". ")[-1]
            )

    def test_retired_values_are_preserved_across_editions(self):
        for i in range(15):
            rs = list(field_editions("confirmation", i, read(AUTHORITY)))
            for j, r in enumerate(rs):
                flags = [s is not None for s in r["spans"]]
                self.assertEqual(r["available"].tolist(), flags)
                self.assertEqual(sum(flags), [3, 0, 1, 2][j])
                for s in rs[0]["spans"]:
                    self.assertIn(s["value"], r["body"])
        scene = profiles()
        keys = [g["source"] for _, g in scene.values()]
        self.assertEqual(len(set(keys)), 1)
        self.assertEqual(
            [bool(g["span"]) for _, g in scene.values()], [True, False, True, False]
        )
        self.assertEqual([g["version"] for _, g in scene.values()], list(range(1, 5)))
        revised = profiles(familiar=True)
        for key, (book, g) in revised.items():
            old, prior = scene[key]
            self.assertEqual(
                (g["answer"], g["source"]), (prior["answer"], prior["source"])
            )
            self.assertGreater(g["version"], prior["version"])
            self.assertNotEqual(
                book.docs[g["source"]]["sections"], old.docs[g["source"]]["sections"]
            )

    def test_rewording_preserves_each_eligible_source_value(self):
        cfg = read(AUTHORITY)
        for index in range(12):
            for row in field_editions("confirmation", index, cfg):
                for status, fields in (
                    (False, False),
                    (True, False),
                    (False, True),
                    (True, True),
                ):
                    body, spans = rewrite(row, cfg, status, fields)
                    if not status and not fields:
                        self.assertEqual((body, spans), (row["body"], row["spans"]))
                    for old, new in zip(row["spans"], spans, strict=True):
                        if old is None:
                            self.assertIsNone(new)
                        else:
                            self.assertEqual(body[slice(*new["span"])], old["value"])

    def test_changed_time_does_not_change_instruction(self):
        row = {"site": 2, "field": 0, "day": 1, "speaker": "am_eric"}
        panel = {k: (b, g) for k, b, g in cases(row, read(DESIGN), vocab())}
        revised, gold = panel["revised"]
        prior, expected = next(
            panel[k] for k in ("first", "second") if panel[k][1]["span"]
        )
        self.assertEqual(gold["source"], expected["source"])
        s = gold["source"]
        txt = prior.docs[s]["sections"]["entry"]
        a, b = expected["span"]["span"]
        self.assertEqual(
            txt[:a] + gold["span"]["value"] + txt[b:],
            revised.docs[s]["sections"]["entry"],
        )
        self.assertNotEqual(gold["answer"], expected["answer"])
        self.assertFalse(panel["empty"][0].docs)

    def test_context_masks_and_field_abstention(self):
        torch.manual_seed(8)
        x = torch.randn(2, 7, 8)
        g = torch.tensor([[0, 0, 1, 1, 2, 2, 2], [0, 0, 0, 1, -1, -1, -1]])
        means, mask = sentence_means(x, g)
        torch.testing.assert_close(means[1, 0], x[1, :3].mean(0))
        self.assertEqual(mask[1].tolist(), [True, True, False])
        model = SupportedReader(8, "factored").eval()
        with torch.no_grad():
            model.authority.weight.zero_()
            model.authority.bias.copy_(torch.tensor([10.0, -10.0, 10.0, -10.0]))
        bundle = {
            "inputs": 8,
            "ordinary_fields": True,
            "operator_head": "factored",
            "contextual_scope": True,
            "field_authority": True,
            "weights": model.state_dict(),
        }
        restored = SpanPolicy.from_bundle(bundle).eval()
        bank = restored.publish(x, g)
        original = ScopedReader.publish(restored, x, g)
        for d in range(5):
            torch.testing.assert_close(bank[0][:, :, 3 * d], original[0][:, :, 3 * d])
            self.assertTrue((bank[0][:, 0, 3 * d + 1] == 1).all())
            self.assertTrue((bank[0][:, 1:, 3 * d + 1] == 0).all())
            torch.testing.assert_close(
                bank[0][:, :, 3 * d + 2], original[0][:, :, 3 * d + 2]
            )
        altered = deepcopy(bundle)
        altered["contextual_scope"] = False
        with self.assertRaises(ValueError):
            SpanPolicy.from_bundle(altered)


if __name__ == "__main__":
    unittest.main()
