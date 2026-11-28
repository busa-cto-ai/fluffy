import unittest

import torch

from .corpus import partition
from .evidence import SpanPolicy
from .inheritance_audio import library
from .inheritance_data import DESIGN, LANGUAGE, pair
from .inheritance_polarity import reverse_verb
from .inheritance_reader import InheritanceHead, InheritanceReader
from .listener_review import read


class InheritanceTests(unittest.TestCase):
    def test_field_level_permission(self):
        # Ordinary rule is sentence 1; only Monday has an exception (sentence 2).
        anchors = torch.full((1, 6, 3), -20.0)
        anchors[0, :, 0] = 0
        anchors[0, 0, 1] = 20
        anchors[0, 1, 2] = 20
        pointers = torch.full((1, 6, 3, 3), -20.0)
        pointers[:, :, :, 0] = 0
        pointers[:, 0, :, 1] = 20
        pointers[:, 1, 1, 2] = 20
        parent = torch.zeros(1, 15, 3)
        parent[:, :, 2] = 30

        def choose(directive, permission, *, disabled=False):
            parts = (
                torch.tensor([directive]),
                torch.tensor([permission]),
                anchors,
                pointers,
                torch.zeros_like(parent),
            )
            return (
                InheritanceHead.resolve(parts, parent, disable_permission=disabled)
                .argmax(-1)[0]
                .tolist()
            )

        self.assertEqual(choose([0, 9], [-9, 9]), [1, 2, 1] + [1] * 12)
        self.assertEqual(choose([0, 9], [9, -9]), [0, 2, 0] + [1] * 12)
        self.assertEqual(choose([0, 9], [-9, 9], disabled=True), [0, 2, 0] + [1] * 12)
        self.assertEqual(choose([9, 0], [-9, 9]), [2] * 15)
        anchors[0, 0, 1] = -20
        self.assertEqual(choose([0, 9], [-9, 9]), [0, 2, 0] + [0] * 12)

    def test_export_with_soft_queries_and_padding(self):
        m = InheritanceReader(8).eval()
        model = SpanPolicy.from_bundle(
            {"inputs": 8, "inheritance_reader": True, "weights": m.state_dict()}
        ).eval()
        x = torch.randn(2, 8, 8)
        groups = torch.tensor([[0, 0, 0, 1, 1, 2, 2, 2], [0, 1, 1, 1, -1, -1, -1, -1]])
        bank = model.publish(x, groups)
        d = torch.rand(2, 1, 5).softmax(-1)
        f = torch.rand(2, 1, 3).softmax(-1)
        scores, left, right = model(bank, d, f)
        joint = (d.unsqueeze(-1) * f.unsqueeze(-2)).flatten(-2)
        torch.testing.assert_close(scores.exp(), joint @ bank[0].transpose(1, 2))
        torch.testing.assert_close(scores.exp().sum(-1), torch.ones(2, 1))
        self.assertTrue((scores[1, :, 3] < -60).all())
        self.assertEqual(left.shape, right.shape)

    def test_editions_share_facts_and_exact_offsets_across_layouts(self):
        design, lang = read(DESIGN), read(LANGUAGE)
        for part in ("fit", "development"):
            changed = 0
            for i in range(48):
                for layout in ("paragraph", "inline"):
                    (a, x, info), (b, y, other) = pair(part, i, layout, design, lang)
                    self.assertEqual(
                        sum(
                            u != v
                            for u, v in zip(a.split(". "), b.split(". "), strict=True)
                        ),
                        1,
                    )
                    for k, g in x.items():
                        h = y[k]
                        idx = 3 * k[0] + k[1]
                        self.assertEqual(
                            bool(info["flips"][idx]), g is None and h is not None
                        )
                        if g:
                            self.assertEqual(g["value"], h["value"])
                        if h:
                            self.assertEqual(b[slice(*h["span"])], h["value"])
                            self.assertEqual(
                                partition(h["value"]),
                                "train" if part == "fit" else "development",
                            )
                        changed += bool(info["flips"][idx])
                    self.assertTrue(torch.equal(info["anchors"], other["anchors"]))
            self.assertGreater(changed, 0)

    def test_new_spoken_editions_isolate_the_instruction_and_the_inherited_fact(self):
        for day in range(5):
            for field in range(2):
                row = {"site": 2, "speaker": "am_eric", "day": day, "field": field}
                cases = {e: (b, g) for e, b, g in library(row)}

                def entry(edit, cases=cases):
                    b, g = cases[edit]
                    return b.docs[g["source"]]["sections"]["entry"]

                self.assertEqual(
                    entry("strict").replace("Never consult", "Always consult"),
                    entry("inherit"),
                )
                time = cases["inherit"][1]["span"]["value"]
                new = cases["revised"][1]["span"]["value"]
                self.assertEqual(entry("inherit").replace(time, new), entry("revised"))
                self.assertNotEqual(time, new)
                self.assertEqual(time < "12:00", field == 0)
                self.assertIsNone(cases["unsupported"][1]["span"])
                self.assertFalse(cases["empty"][0].docs)
                for edit in ("strict", "inherit"):
                    pack, gold = cases[edit]
                    changed, target = reverse_verb(edit, pack, gold)
                    text = changed.docs[target["source"]]["sections"]["entry"]
                    self.assertEqual(target["answer"], gold["answer"])
                    self.assertEqual(target["source"], gold["source"])
                    self.assertGreater(target["version"], gold["version"])
                    if edit == "inherit":
                        self.assertIn("Never disregard", text)
                        self.assertEqual(text[slice(*target["span"]["span"])], time)
                    else:
                        self.assertIn("Always disregard", text)
                        self.assertIsNone(target["span"])


if __name__ == "__main__":
    unittest.main()
