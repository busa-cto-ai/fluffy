import unittest
from collections import Counter

from .mixed_notices import ARMS, passages
from .service_notice_calls import trials
from .service_notice_layout import layout
from .service_notices import CLOCK, panel, render_view


class MixedNoticeTests(unittest.TestCase):
    def test_same_sentence_exposures_across_training_layouts(self):
        for i in range(24):
            inventories = []
            for arm in ARMS:
                records = list(passages("train", i, arm))
                by_key = {}
                for r in records:
                    lines = r["body"].removesuffix(".").split(". ")
                    for k, text, flag in zip(r["keys"], lines, r["route"], strict=True):
                        self.assertNotIn(k, by_key)
                        by_key[k] = (text, flag)
                    for span in filter(None, r["gold"]):
                        self.assertEqual(r["body"][slice(*span["span"])], span["value"])
                self.assertEqual(set(by_key), set(range(6)))
                inventories.append(by_key)
            self.assertEqual(*inventories)

    def test_matched_status_and_disjoint_books(self):
        for i in range(12):
            train = next(passages("train", i, "mixed"))
            for edition in range(4):
                a, b = passages("development", i, "mixed", edition)
                self.assertEqual(a["status"], b["status"])
                self.assertNotEqual(a["book"], train["book"])
                self.assertNotEqual(a["body"], train["body"])
                self.assertEqual(len(set(a["keys"]) | set(b["keys"])), 6)

    def test_clock_offsets_and_whole_literal(self):
        body = "Monday 10 AM to Noon. Tuesday 10 AM to 5pm."
        for view in ("raw", "canonical"):
            rendered, spans = render_view(body, view)
            self.assertEqual(
                [v for v, _ in spans], ["10:00", "12:00", "10:00", "17:00"]
            )
            for _, s in spans:
                self.assertEqual(rendered[slice(*s["span"])], s["value"])
            self.assertNotEqual(spans[0][1]["span"], spans[2][1]["span"])
        self.assertIsNone(CLOCK.fullmatch("10 AM to Noon"))
        self.assertIsNone(CLOCK.fullmatch("24:15"))

    def test_gold_separate_from_published_text_and_empty_control(self):
        counts = Counter()
        for r, pack in panel():
            doc = pack.docs[r["source"]]
            self.assertEqual(doc["sections"], {"entry": r["body"]})
            self.assertEqual(doc["version"], r["version"])
            if r["span"]:
                self.assertEqual(
                    r["body"][slice(*r["span"]["span"])], r["span"]["value"]
                )
            counts[r["view"], r["scope"]] += 1
        self.assertEqual(counts["raw", "supported"], 25)
        self.assertEqual(counts["raw", "closed"], 4)
        self.assertEqual(counts["raw", "unstated"], 3)
        empty = [r for r, p in trials() if r["view"] == "empty" and not p.docs]
        self.assertEqual(
            len(empty), len({(r["site"], r["day"], r["field"]) for r in empty})
        )
        self.assertGreater(len(empty), 0)

    def test_row_intervention_keeps_the_correct_clock_occurrence(self):
        for row, _ in panel():
            if "\n" not in row["body"]:
                continue
            for mode in ("delimit_rows", "requested_row"):
                body, gold = layout(row, mode)
                if gold is None:
                    self.assertIsNone(row["span"])
                else:
                    self.assertEqual(body[slice(*gold["span"])], row["span"]["value"])
                if mode == "requested_row":
                    self.assertEqual(len(body.splitlines()), 1)
