import unittest

import torch

from .corpus import partition
from .evidence import SpanPolicy
from .governing_audio import weekday_books
from .governing_clock_words import normalize_clock
from .governing_data import document
from .governing_language import LANGUAGE, edited_document
from .governing_reader import GoverningHead, GoverningReader
from .governing_wording import rewrite
from .listener_review import read


class GoverningRuleTests(unittest.TestCase):
    def test_asr_clock_spelling_preserves_digits_and_requires_meridiem(self):
        self.assertEqual(normalize_clock("6 o 5 p.m."), "6:05 p.m.")
        self.assertEqual(normalize_clock("6 o 9 AM"), "6:09 AM")
        for text in ("room 6 o 5", "16 o 5 p.m.", "6 o 15 p.m.", "6:15 pm"):
            self.assertEqual(normalize_clock(text), text)

    def test_rewording_preserves_rule_labels_and_exact_values(self):
        lang = read(LANGUAGE)
        for field in ("headings", "fields"):
            fit = {p for group in lang["fit_" + field] for p in group}
            fresh = {p for group in lang["fresh_" + field] for p in group}
            self.assertFalse(fit & fresh)
        for part, split, ep in (("fit", "fit", 17), ("fresh", "development", 88012)):
            for layout in ("inline", "paragraph"):
                for edit in ("default", "exception", "deleted", "revised", "moved"):
                    original = document(split, ep, layout, edit)
                    rewritten = edited_document(ep, layout, edit, part, 0, lang)
                    self.assertNotEqual(original["body"], rewritten["body"])
                    for k in ("headings", "owners", "fields"):
                        self.assertEqual(original[k], rewritten[k])
                    for query, wanted in original["gold"].items():
                        got = rewritten["gold"][query]
                        self.assertEqual(
                            wanted and wanted["value"], got and got["value"]
                        )
                        if got:
                            self.assertEqual(
                                rewritten["body"][slice(*got["span"])], got["value"]
                            )

    def test_applicable_heading_controls_every_requested_field(self):
        # A complete default, a weekday heading, then a single closing clause attached to it.
        scope = torch.full((1, 5, 4), -8.0)
        scope[:, :, 1] = 4
        scope[:, 0, 2] = 9
        links = torch.tensor(
            [[[0.0, 9.0, 0.0, 0.0], [0.0, 0.0, 9.0, 0.0], [0.0, 0.0, 9.0, 0.0]]]
        )
        fields = torch.tensor(
            [[[9.0, 9.0, 9.0], [-8.0, -8.0, -8.0], [-8.0, 9.0, -8.0]]]
        )
        valid = torch.tensor([[True, True, True]])
        scores = GoverningHead.answer((scope, links, fields), valid, hard=True).argmax(
            -1
        )
        self.assertEqual(scores.tolist(), [[0, 3, 0] + [1, 1, 1] * 4])
        scope[:, :, 0] = 10
        self.assertTrue(
            (
                GoverningHead.answer((scope, links, fields), valid, hard=True).argmax(
                    -1
                )
                == 0
            ).all()
        )

    def test_export_accepts_soft_queries_and_masks_padded_sentences(self):
        torch.manual_seed(81)
        model = GoverningReader(12).eval()
        clone = SpanPolicy.from_bundle(
            {"inputs": 12, "governing_rule_reader": True, "weights": model.state_dict()}
        ).eval()
        x = torch.randn(2, 5, 12)
        g = torch.tensor([[0, 0, 1, 2, 2], [0, 0, 0, -1, -1]])
        bank = clone.publish(x, g)
        self.assertEqual(bank[0].shape, (2, 4, 15))
        d = torch.softmax(torch.randn(2, 2, 5), -1)
        f = torch.softmax(torch.randn(2, 2, 3), -1)
        s, left, right = clone(bank, d, f)
        mix = (d.unsqueeze(-1) * f.unsqueeze(-2)).flatten(-2)
        torch.testing.assert_close(s.exp(), mix @ bank[0].transpose(1, 2))
        self.assertTrue((s[1, :, 2:] < -60).all())
        self.assertEqual(left.shape, right.shape)
        self.assertTrue(torch.isfinite(s).all())

    def test_labels_survive_edits_and_paragraph_boundaries(self):
        for part, split in (("fit", "train"), ("development", "development")):
            for ep in range(18):
                for edit in ("default", "exception", "moved", "deleted", "revised"):
                    a, b = [
                        document(part, ep, l, edit) for l in ("inline", "paragraph")
                    ]
                    for k, v in a["gold"].items():
                        alt = b["gold"][k]
                        self.assertEqual(v and v["value"], alt and alt["value"])
                        if alt:
                            start, end = alt["span"]
                            self.assertEqual(b["body"][start:end], alt["value"])
                            self.assertEqual(partition(alt["value"]), split)
                            idx = b["body"][:start].count(". ")
                            self.assertEqual(b["owners"][idx], b["headings"][k[0]])
                            self.assertTrue(b["fields"][idx][k[1]])
                    if edit == "deleted":
                        self.assertIsNone(
                            b["gold"][b["target_day"], b["missing_field"]]
                        )
        r = rewrite("development", 1, "paragraph", "revised", True, True)
        for span in filter(None, r["gold"].values()):
            self.assertEqual(r["body"][slice(*span["span"])], span["value"])

    def test_inheritance_changes_only_the_instruction_and_expected_value(self):
        for day in range(5):
            for field in range(2):
                panel = {
                    (l, e): (p, r)
                    for l, e, p, r in weekday_books({"day": day, "field": field})
                }
                self.assertEqual(len(panel), 11)
                base = panel["inline", "default"][1]
                parent, deleted = panel["inline", "deleted"]
                child, inherit = panel["inheritance", "inherit"]
                self.assertIsNone(deleted["span"])
                self.assertEqual(inherit["answer"], base["answer"])
                a = parent.docs[deleted["source"]]["sections"]["entry"]
                b = child.docs[inherit["source"]]["sections"]["entry"]
                self.assertEqual(
                    a.replace(
                        "A listed day replaces the weekday entry in full.",
                        "For a listed day, use the ordinary weekday value for any detail its entry does not change.",
                    ),
                    b,
                )
                self.assertNotEqual(deleted["version"], inherit["version"])


if __name__ == "__main__":
    unittest.main()
