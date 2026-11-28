import unittest
from collections import Counter, defaultdict
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from src.codec import FRAME

from .callers import AcousticPolicy, WeekdaySpotter
from .spotter_train import time_loss
from .weekday_fit import DayReadout
from .weekday_speakers import fresh_cases, scripts
from .weekday_states import turns


class WeekdayTest(unittest.TestCase):
    def test_end_of_turn_grace_merges_pauses_and_preserves_original_decision_frames(
        self,
    ):
        from experiments.phase_b.b2_duplex.code import session

        def decisions(grace, levels):
            codec = SimpleNamespace(
                model=SimpleNamespace(
                    streaming=lambda _: nullcontext(),
                    encode=lambda x: x.mean(-1, keepdim=True),
                )
            )
            clock = session.Session(
                SimpleNamespace(input=codec, device="cpu"), endpoint_grace_ticks=grace
            )
            spans = []

            def record(seq):
                spans.append((clock.tick, seq.flatten().tolist()))
                return []

            clock.decide = record
            try:
                with patch.object(
                    session, "features", side_effect=lambda _, codes: codes
                ):
                    for level in levels:
                        clock.step(np.full(FRAME, level, dtype="<i2"))
            finally:
                clock.close()
            return spans

        speech = [2200] * 3
        for gap, count in ((4, 1), (5, 1), (6, 2)):
            self.assertEqual(
                len(decisions(2, [*speech, *([0] * gap), *speech, *([0] * 6)])), count
            )
        original = decisions(0, [*speech, *([0] * 6)])
        delayed = decisions(2, [*speech, *([0] * 6)])
        self.assertEqual(delayed[0][0], original[0][0] + 2)
        self.assertEqual(delayed[0][1], original[0][1])

    def test_spotter_uses_only_current_and_four_prior_valid_frames(self):
        head = WeekdaySpotter(16).eval()
        x = torch.randn(2, 12, 16)
        n = torch.tensor([8, 12])
        before = head.frames(x, n)
        altered = x.clone()
        altered[0, 8:] = 100
        altered[1, 4] += 10
        after = head.frames(altered, n)
        torch.testing.assert_close(before[0], after[0])
        torch.testing.assert_close(before[1, :4], after[1, :4])
        torch.testing.assert_close(before[1, 9:], after[1, 9:])
        self.assertTrue(before[0, 8:].isneginf().all())
        torch.testing.assert_close(head(x, n)[0], head(x[:1, :8], n[:1])[0])
        loss = time_loss(before, torch.tensor([0, 4]), torch.tensor([[0, 8], [0, 12]]))
        self.assertAlmostEqual(float(loss.detach()), 0.0, places=6)

    def test_loaded_spotter_changes_only_the_weekday_output(self):
        base = AcousticPolicy().eval()
        x = torch.randn(2, 11, 1024)
        n = torch.tensor([7, 11])
        with torch.no_grad():
            baseline = base(x, n)
            base.weekday_spotter = WeekdaySpotter(192)
            model = AcousticPolicy.from_weights(base.state_dict()).eval()
            outputs = model(x, n)
            for i in (0, 2):
                torch.testing.assert_close(baseline[i], outputs[i], rtol=0, atol=0)
            torch.testing.assert_close(
                outputs[1], base.weekday_spotter(base.input(x), n)
            )

    def test_position_panel_pairs_words_sources_and_requested_values(self):
        groups = defaultdict(list)
        for q, c, pack, gold in fresh_cases("development", "position"):
            groups[q["speaker"], q["site"], q["day"], c].append((q, pack, gold))
        self.assertEqual(len(groups), 90)
        for rows in groups.values():
            self.assertEqual({q["family"] for q, _, _ in rows}, {0, 1, 2})
            self.assertEqual(
                len(
                    {
                        tuple(sorted(q["text"].lower().rstrip(".").split()))
                        for q, _, _ in rows
                    }
                ),
                1,
            )
            for _, pack, gold in rows[1:]:
                self.assertEqual(pack.docs, rows[0][1].docs)
                self.assertEqual(gold, rows[0][2])

    def test_only_day_readout_changes_in_served_weights(self):
        model = AcousticPolicy(16).eval()
        head = DayReadout(model)
        x = torch.randn(3, 8, 16)
        n = torch.tensor([1, 4, 8])
        old = model.readout(x, n)
        torch.testing.assert_close(head(x, n), old[1])
        with torch.no_grad():
            head.pool.weight.uniform_(-2, 2)
            head.head.weight.normal_()
            head.install(model)
        new = model.readout(x, n)
        torch.testing.assert_close(new[1], head(x, n))
        for i in (0, 2):
            torch.testing.assert_close(new[i], old[i], rtol=0, atol=0)

    def test_attention_mass_uses_only_valid_frames_and_respects_word_interval(self):
        from .weekday_localization_fit import mass_loss

        head = DayReadout(AcousticPolicy(16))
        x = torch.randn(2, 5, 16)
        lengths = torch.tensor([3, 5])
        with torch.no_grad():
            head.pool.weight.zero_()
        target = torch.tensor([[1, 3], [2, 3]])
        expected = -torch.log(torch.tensor([2 / 3, 1 / 5])).mean()
        torch.testing.assert_close(mass_loss(head, x, lengths, target), expected)
        torch.testing.assert_close(
            mass_loss(head, x, lengths, torch.tensor([[0, 3], [0, 5]])),
            torch.tensor(0.0),
        )

    def test_fronted_question_changes_only_word_order_and_uses_the_same_editions(self):
        strip = lambda s: sorted(s.lower().rstrip("?").split())
        for a, b in zip(
            fresh_cases("development"),
            fresh_cases("development", "fronted"),
            strict=True,
        ):
            self.assertEqual(a[0]["speaker"], b[0]["speaker"])
            self.assertEqual(strip(a[0]["text"]), strip(b[0]["text"]))
            self.assertNotEqual(a[0]["id"], b[0]["id"])
            self.assertEqual(a[1], b[1])
            self.assertEqual(a[2].docs, b[2].docs)
            self.assertEqual(a[3], b[3])

    def test_matched_scripts_voice_splits_and_editions(self):
        train = list(scripts("fit"))
        counts = [
            Counter(r["text"] for r in train if arm in r["arms"])
            for arm in ("familiar", "varied")
        ]
        self.assertEqual(counts[0], counts[1])
        self.assertEqual(len(counts[0]), 135)
        self.assertEqual(set(counts[0].values()), {2})
        voices = [
            {r["speaker"] for r in scripts(k)} for k in ("fit", "calibration", "fresh")
        ]
        self.assertEqual(list(map(len, voices)), [6, 2, 2])
        self.assertFalse(
            (voices[0] & voices[1]) | (voices[1] & voices[2]) | (voices[0] & voices[2])
        )
        groups = defaultdict(list)
        for q, c, pack, gold in fresh_cases("development"):
            groups[q["speaker"], q["site"], q["field"], c].append((q, pack, gold))
        self.assertEqual(len(groups), 54)
        for (*_, c), rows in groups.items():
            self.assertEqual({r[0]["day"] for r in rows}, set(range(5)))
            self.assertEqual(len({r[1].scope for r in rows}), 1)
            if c == "empty":
                self.assertTrue(
                    all(not pack.docs and not g["evidence"] for _, pack, g in rows)
                )
            else:
                self.assertEqual(len({r[2]["evidence"]["value"] for r in rows}), 4)

    def test_four_quiet_ticks_end_a_turn_and_two_frames_supply_preroll(self):
        frames = np.zeros((24, FRAME), dtype=np.int16)
        frames[[3, 7, 12, 16]] = 500
        self.assertEqual(turns(frames), [(1, 12), (10, 21)])
        with self.assertRaises(ValueError):
            turns(frames[:19])
