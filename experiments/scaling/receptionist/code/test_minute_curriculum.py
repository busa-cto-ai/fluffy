import unittest
from collections import Counter

from .corpus import inventory, partition
from .minute_curriculum_data import FRESH, TRAIN, design
from .schedule_voice_minutes import cases


class MinuteCurriculumTests(unittest.TestCase):
    def test_training_covers_minutes_in_both_fields_and_meridiems(self):
        panels = design()
        for i, split in enumerate(TRAIN):
            rows = panels[split]
            self.assertEqual(len(set(rows)), 120)
            self.assertEqual({f for f, _ in rows}, {i // 2})
            self.assertEqual({int(v[:2]) // 12 for _, v in rows}, {i % 2})
            self.assertEqual(
                Counter(int(v[3:]) for _, v in rows), dict.fromkeys(range(60), 2)
            )
            self.assertEqual({partition(v) for _, v in rows}, {"train"})
        self.assertEqual(len({v for s in TRAIN for _, v in panels[s]}), 240)

    def test_fresh_and_diagnostic_clocks_stay_out_of_the_new_training_sets(self):
        panels = design()
        known = {v for _, opening, closing in cases() for v in (opening, closing)}
        known.update(f"18:{m}" for m in (13, 14, 16, 17, 18, 19))
        fresh = {v for _, v in panels[FRESH]}
        train = {v for split in TRAIN for _, v in panels[split]}
        self.assertTrue(train.isdisjoint(known | fresh))
        self.assertTrue(
            fresh.isdisjoint(known | set(inventory("development", "opening")))
        )
        self.assertEqual({partition(v) for v in fresh}, {"development"})
        self.assertEqual(len(fresh), 52)
        self.assertEqual(len({v[3:] for v in fresh}), len(fresh))
