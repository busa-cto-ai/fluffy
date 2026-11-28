import re
import unittest
from collections import Counter

from .field_binding_data import CONFIG
from .listener_review import read
from .placement_browser import fresh
from .placement_data import books, layouts
from .placement_eval import totals
from .placement_wording import rewrite


class PlacementTest(unittest.TestCase):
    def test_wording_intervention_changes_only_the_selected_phrases(self):
        rules = read(CONFIG)
        row = next(
            r for r in books("reserved", 500400, 1) if r["edit"] == "only-requested"
        )
        self.assertEqual(rewrite(row, rules, "unchanged"), row)
        status = rewrite(row, rules, "familiar-status")["body"]
        facts = rewrite(row, rules, "familiar-field")["body"]
        for j, value in enumerate(row["values"]):
            old = next(s for s in row["body"][:-1].split(". ") if value in s)
            if old.startswith("Every weekday, "):
                fact, notice = (
                    old.removeprefix("Every weekday, ").removesuffix(")").split(" (")
                )
            else:
                notice, fact = old.split(": every weekday, ")
            self.assertIn(notice, facts)
            self.assertIn(fact, status)
            self.assertIn(rules["fields"][1][j].format(value), facts)
        self.assertEqual(status.count(rules["status"][0][0]), 1)
        self.assertEqual(status.count(rules["status"][0][1]), 2)

    def test_pair_preserves_indices_values_and_relocates_each_notice(self):
        for row in books("reserved", 500400, 1):
            (a, original, old), (b, moved, new) = layouts(row)
            self.assertEqual((a, b), ("original", "moved"))
            self.assertNotEqual(original, moved)
            self.assertEqual(
                Counter(re.findall(r"\w+", original.lower())),
                Counter(re.findall(r"\w+", moved.lower())),
            )
            for body, spans in ((original, old), (moved, new)):
                for value, span in zip(row["values"], spans, strict=True):
                    left, right = span["span"]
                    self.assertEqual(body[left:right], value)
            for first, second in zip(
                original[:-1].split(". "), moved[:-1].split(". "), strict=True
            ):
                self.assertNotEqual(
                    first.startswith("Every weekday,"),
                    second.startswith("Every weekday,"),
                )

    def test_browser_revisions_independently_keep_or_withdraw_each_visible_value(self):
        current, revised, opened, closed, empty = list(fresh(600000))
        self.assertEqual(
            len({r[1].scope for r in (current, revised, opened, closed, empty)}), 1
        )
        self.assertEqual(
            len({r[2]["source"] for r in (current, revised, opened, closed)}), 1
        )
        self.assertEqual(
            [r[2]["version"] for r in (current, revised, opened, closed)],
            [51, 52, 53, 54],
        )
        for f, withdrawal, survivor in (
            ("opening", opened, closed),
            ("closing", closed, opened),
        ):
            value = revised[2]["spans"][f]["value"]
            self.assertNotEqual(current[2]["spans"][f]["value"], value)
            self.assertIsNone(withdrawal[2]["spans"][f])
            self.assertIn(
                value, withdrawal[1].docs[withdrawal[2]["source"]]["sections"]["entry"]
            )
            self.assertEqual(survivor[2]["spans"][f]["value"], value)
        self.assertFalse(empty[1].docs)

    def test_false_abstention_and_exposing_withdrawn_value_are_separate(self):
        span = {"value": "08:00", "span": [5, 10]}
        base = {"panel": "p", "book": 0, "edit": "e", "gold": [span, None]}
        a = base | {"layout": "original", "predicted": {"arm": [None, None]}}
        b = base | {"layout": "moved", "predicted": {"arm": [span, span]}}
        summary = totals([a, b], "arm")["p"]
        self.assertEqual(summary["complete_books"], 0)
        counts = summary["layouts"]["both"]
        self.assertEqual(
            (counts["exact"], counts["current_exact"], counts["withdrawn_returned"]),
            (0, 1, 1),
        )


if __name__ == "__main__":
    unittest.main()
