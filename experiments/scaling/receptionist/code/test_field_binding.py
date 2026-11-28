import unittest

import torch

from .binding_browser import profiles as crossed_profiles
from .binding_conflicts import notices
from .binding_human import books
from .binding_reader import BindingReader
from .corpus import partition
from .field_binding_data import CONFIG, editions
from .listener_review import read
from .scope_support_review import profiles


class FieldBindingTests(unittest.TestCase):
    def test_split_wording_and_values(self):
        cfg = read(CONFIG)
        for i in range(30):
            for part in ("train", "seen", "crossed", "novel"):
                rows = list(editions(part, i, cfg))
                self.assertEqual(len({tuple(r["order"]) for r in rows}), 1)
                self.assertEqual(len({tuple(r["values"]) for r in rows}), 1)
                for j, v in enumerate(rows[0]["values"]):
                    self.assertEqual(
                        partition(v), "train" if part == "train" else "development"
                    )
                    for row in rows:
                        self.assertIn(v, row["body"])
                        span = row["spans"][j]
                        self.assertEqual(span is not None, row["current"][j])
                        if span:
                            self.assertEqual(row["body"][slice(*span["span"])], v)
                for s, f in rows[0]["combinations"]:
                    if part != "novel":
                        self.assertEqual((s + f) % 4 == 0, part == "crossed")
            a = next(editions("seen", i, cfg))
            for part in ("crossed", "novel"):
                b = next(editions(part, i, cfg))
                self.assertEqual((a["values"], a["order"]), (b["values"], b["order"]))

    def test_duplicate_and_telephone_edits(self):
        for i in range(12):
            first, second, retired, ambiguous = notices(i, "crossed", read(CONFIG))
            j = first["field"]
            self.assertCountEqual(first["body"].split(), second["body"].split())
            self.assertNotEqual(first["spans"][j]["value"], second["spans"][j]["value"])
            self.assertIsNone(retired["spans"][j])
            self.assertIsNone(ambiguous["spans"][j])
            edits = list(books(i))
            live = (
                edits[0][1].docs[edits[0][2]["source"]]["sections"]["entry"].split(". ")
            )
            for k, (_, pack, gold) in enumerate(edits[1:3]):
                changed = pack.docs[gold["source"]]["sections"]["entry"].split(". ")
                self.assertEqual(
                    sum(a != b for a, b in zip(live, changed, strict=True)), 1
                )
                self.assertIsNone(gold["spans"][("opening", "closing")[k]])
                self.assertIsNotNone(gold["spans"][("closing", "opening")[k]])
            self.assertFalse(edits[3][1].docs)

    def test_browser_rewording_preserves_facts_and_gold(self):
        for key, (pack, gold) in crossed_profiles().items():
            original, ref = profiles()[key]
            self.assertEqual(
                (gold["source"], gold["answer"]), (ref["source"], ref["answer"])
            )
            self.assertEqual(gold["version"], ref["version"] + 200)
            source = gold["source"]
            body = pack.docs[source]["sections"]["entry"]
            self.assertNotEqual(body, original.docs[source]["sections"]["entry"])
            if gold["span"]:
                self.assertEqual(
                    body[slice(*gold["span"]["span"])], ref["span"]["value"]
                )

    def test_status_and_field_resolution_masks_padding_and_preserves_parent(self):
        torch.manual_seed(19)
        model = BindingReader(8, "factored").eval()
        with torch.no_grad():
            for head in (model.binding.status, model.binding.field):
                head.weight.zero_()
                head.bias.zero_()
            model.binding.status.weight[:, :3] = torch.eye(3)
            model.binding.field.weight[:, 3:6] = torch.eye(3)
        means = torch.zeros((2, 4, 8))
        means[0, 0, [1, 3]] = 1  # Current opening
        means[0, 1, [2, 4]] = 1  # Retired closing
        means[0, 2, [1, 5]] = 1  # Current room
        means[0, 3, [1, 3]] = 1  # A second opening if actually present
        valid = torch.tensor([[True, True, True, False], [True, True, True, False]])
        active, scores = model.binding.route(means, valid)
        self.assertEqual(active.tolist(), [True, False])
        self.assertEqual(scores[0, :, :3].argmax(0).tolist(), [1, 0, 3])
        valid[0, 3] = True
        self.assertEqual(
            model.binding.route(means, valid)[1][0, :, :3].argmax(0).tolist(), [0, 0, 3]
        )
        groups = torch.tensor([[0, 0, 1, 1]])
        background = means[1:2]
        parent = super(BindingReader, model).publish(background, groups)
        current = model.publish(background, groups)
        for x, y in zip(parent, current, strict=True):
            torch.testing.assert_close(x, y)
