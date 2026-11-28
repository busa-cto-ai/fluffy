import unittest

import numpy as np
import torch

from .field_binding_data import CONFIG
from .listener_review import read
from .recorded_fields import editions
from .telephone_binding_audit import labels
from .telephone_data import SPLITS
from .telephone_views import channel
from .telephone_views_eval import totals
from .telephone_views_fit import matched_bank
from .telephone_views_reader import move_status


class TelephoneViewTests(unittest.TestCase):
    def test_moving_authority_preserves_binding_and_recomputes_the_literal_offsets(
        self,
    ):
        for edit, pack, gold in editions(53000, 0):
            if edit == "empty":
                continue
            moved, ref = move_status(pack, gold)
            source = gold["source"]
            self.assertEqual(ref["source"], source)
            before_labels = labels(pack.docs[source]["sections"]["entry"], read(CONFIG))
            self.assertEqual(
                labels(moved.docs[source]["sections"]["entry"], read(CONFIG)),
                before_labels,
            )
            by_field = dict(zip(*before_labels, strict=True))
            self.assertEqual(by_field[0], 2 if edit == "opening-withdrawn" else 1)
            self.assertEqual(by_field[1], 2 if edit == "closing-withdrawn" else 1)
            self.assertEqual(moved.docs[source]["version"], gold["version"] + 100)
            for field, span in ref["spans"].items():
                if gold["spans"][field] is None:
                    self.assertIsNone(span)
                    continue
                start, end = span["span"]
                self.assertEqual(
                    moved.docs[source]["sections"]["entry"][start:end],
                    gold["spans"][field]["value"],
                )
            restored, restored_ref = move_status(moved, ref)
            self.assertEqual(
                restored.docs[source]["sections"], pack.docs[source]["sections"]
            )
            self.assertEqual(restored_ref["spans"], gold["spans"])

    def test_deterministic_channel_and_rate_direction(self):
        wave = np.rint(
            4000 * np.sin(np.arange(24000) * 2 * np.pi * 170 / 24000)
        ).astype("<i2")
        slow, meta = channel(wave, "training-only-id", 0)
        again, other = channel(wave, "training-only-id", 0)
        fast, _ = channel(wave, "training-only-id", 1)
        self.assertEqual(meta, other)
        np.testing.assert_array_equal(slow, again)
        self.assertGreater(len(slow), len(wave))
        self.assertLess(len(fast), len(wave))
        self.assertGreater(np.abs(fast.astype(float)).mean(), 100)

    def test_source_matched_arms_and_rejection(self):
        state = torch.zeros(3, 2)
        row = {
            "id": "a",
            "field": 3,
            "channel": "telephone",
            "sha256": "source",
            "split": SPLITS["fit"],
        }
        old = {"rows": [row], "states": [state]}
        item = {
            "id": "a",
            "field": 3,
            "view": 0,
            "split": SPLITS["fit"],
            "wav_sha256": "source",
        }
        varied = {
            "rows": [item, dict(item, id="excluded")],
            "states": [state + 1, state + 2],
        }
        a = matched_bank(old, varied, "repeat-channel")
        b = matched_bank(old, varied, "varied-channel")
        self.assertEqual(a["rows"], b["rows"])
        self.assertEqual(len(b["states"]), 2)
        self.assertTrue(a["states"][1].equal(a["states"][0]))
        self.assertTrue(b["states"][1].equal(b["states"][0] + 1))
        for change in (
            {"split": "development"},
            {"field": 1},
            {"wav_sha256": "different"},
        ):
            with self.assertRaises(ValueError):
                matched_bank(
                    old, {"rows": [item | change], "states": [state]}, "varied-channel"
                )

    def test_empty_directory_credit_does_not_require_other_editions_to_pass(self):
        base = {
            "field_correct": True,
            "joint": True,
            "source_version": True,
            "exact_spans": True,
            "one_after_end": True,
            "abstained": True,
        }
        scores = {
            e: dict(base)
            for e in (
                "current",
                "revised",
                "opening-withdrawn",
                "closing-withdrawn",
                "empty",
            )
        }
        records = [
            {
                "panel": "telephone",
                "scores": scores | {"revised": base | {"joint": False}},
                "baseline": scores,
            }
        ]
        counts = totals(records)
        self.assertEqual(
            (counts["lost"], counts["empty_abstain"], counts["all_five"]), (1, 1, 0)
        )
