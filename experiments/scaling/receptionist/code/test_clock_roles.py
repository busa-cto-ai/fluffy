import unittest
from collections import Counter

import torch

from .clock_roles_branches import branch_trials, entries
from .clock_roles_calls import schedule
from .clock_roles_data import editions, inventory_for
from .clock_roles_fit import draw_twins
from .clock_roles_pooling import boundaries
from .corpus import partition


class ClockRolesTest(unittest.TestCase):
    def test_status_regions_exclude_the_literal_but_keep_negation_and_last_word(self):
        body = (
            "Cancellation denied: every weekday, doors open at 09:20. "
            "Every weekday, doors close at 15:10 (No longer valid). "
            "For weekday visits, check in at room 386 — Still current."
        )
        rows = list(boundaries(body))
        for segments, (notice, last, literal) in zip(
            rows,
            [
                ("Cancellation denied", "denied", "09:20"),
                ("No longer valid", "valid", "15:10"),
                ("Still current", "current", "386"),
            ],
            strict=True,
        ):
            self.assertEqual(body[slice(*segments["notice"])], notice)
            self.assertEqual(body[slice(*segments["final_notice_word"])], last)
            self.assertIn(literal, body[slice(*segments["fact"])])

    def test_moving_schedules_preserves_sources_and_only_retires_the_requested_field(
        self,
    ):
        documents = entries()
        for field in range(3):
            values = []
            for site in range(3):
                current, moved, withdrawn, empty = branch_trials(site, field, documents)
                source = current[2]["source"]
                self.assertEqual(moved[2]["source"], source)
                self.assertEqual(withdrawn[2]["source"], source)
                self.assertEqual(
                    [t[2]["version"] for t in (current, moved, withdrawn)], [81, 82, 83]
                )
                values.append((current[2]["span"]["value"], moved[2]["span"]["value"]))
                self.assertIsNone(withdrawn[2]["span"])
                self.assertIn(
                    values[-1][1], withdrawn[1].docs[source]["sections"]["entry"]
                )
                for key, doc in moved[1].docs.items():
                    if key != source:
                        self.assertEqual(doc, withdrawn[1].docs[key])
                self.assertFalse(empty[1].docs)
            self.assertEqual(len({a for a, b in values}), 3)
            self.assertEqual(
                [b for a, b in values], [values[(i + 1) % 3][0] for i in range(3)]
            )

    def test_twins_match_supervision_and_literal_frequency_per_update(self):
        def draw(cross):
            return draw_twins(torch.Generator().manual_seed(14), 384, cross)

        b, e, r, f = draw(False)
        b2, e2, r2, f2 = draw(True)
        self.assertTrue(
            all(
                torch.equal(left, right)
                for left, right in zip((b, e, f), (b2, e2, f2), strict=True)
            )
        )
        # Twin books share a clock triple per edit but describe it independently.
        self.assertCountEqual(
            zip((b // 2).tolist(), e.tolist(), r.tolist(), f.tolist()),
            zip((b2 // 2).tolist(), e2.tolist(), r2.tolist(), f2.tolist()),
        )
        self.assertTrue(torch.equal(r[:48], r[48:]))
        self.assertTrue(torch.equal(1 - r2[:48], r2[48:]))

    def test_withdrawals_retain_values_and_the_middle_clock_changes_role(self):
        for split, style in (("train", "broad"), ("development", "fresh")):
            left = list(editions(split, 808000, style))
            right = list(editions(split, 808001, style))
            for a, b in zip(left, right, strict=True):
                self.assertEqual(a["active"], b["active"])
                self.assertEqual(
                    [v["value"] for v in a["full"]], [v["value"] for v in b["full"]]
                )
                for val, active, gold in zip(
                    a["full"], a["active"], a["gold"], strict=True
                ):
                    first, last = val["span"]
                    self.assertEqual(a["body"][first:last], val["value"])
                    self.assertEqual(partition(val["value"]), split)
                    self.assertEqual(gold, val if active else None)
            for early, late in zip(left[::2], left[1::2], strict=True):
                self.assertEqual(early["full"][1]["value"], late["full"][0]["value"])
                self.assertEqual(early["active"], late["active"])

    def test_only_authority_words_change_between_training_vocabularies(self):
        for a, b in zip(
            editions("train", 800043, "narrow"),
            editions("train", 800043, "broad"),
            strict=True,
        ):
            for prop in ("book", "edit", "role", "order", "active"):
                self.assertEqual(a[prop], b[prop])
            self.assertEqual(
                [s["value"] for s in a["full"]], [s["value"] for s in b["full"]]
            )
        train, train_fields = inventory_for("broad")
        held, held_fields = inventory_for("fresh")
        self.assertTrue(
            {v for pair in train for v in pair}.isdisjoint(
                v for pair in held for v in pair
            )
        )
        self.assertTrue(
            {v for group in train_fields for v in group}.isdisjoint(
                v for group in held_fields for v in group
            )
        )

    def test_nine_editions_share_scope_and_serve_exact_offsets(self):
        cases = list(schedule(950000))
        self.assertEqual(len(cases), 9)
        self.assertEqual(len({pack.scope for _, pack, _ in cases}), 1)
        self.assertEqual(len({gold["version"] for _, _, gold in cases[:-1]}), 8)
        self.assertEqual(len({gold["source"] for _, _, gold in cases[:-1]}), 1)
        status = Counter()
        for name, pack, gold in cases[:-1]:
            body = pack.docs[gold["source"]]["sections"]["entry"]
            for f, s in gold["spans"].items():
                status[f, s is None] += 1
                if s:
                    self.assertEqual(body[slice(*s["span"])], s["value"])
            self.assertIsNotNone(gold["source"])
        self.assertEqual(set(status.values()), {4})
        self.assertFalse(cases[-1][1].docs)
