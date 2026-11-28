"""Regressions in numeric transcript scoring, split isolation and unvoiced analysis."""

import json
import unittest

import numpy as np
import torch

from src.codec import FRAME

from .acoustic_code_fit import code_objective
from .carrier_data import (
    DEPTH,
    DEPTH_TRANSFER,
    LOSS_BALANCE,
    LOSS_TRANSFER,
    PAIRED,
    TRANSFER,
)
from .carrier_data import DESIGN as CARRIER_DESIGN
from .codec_depth import CodeTables, DepthHead
from .confirmation_fit import match_frames
from .corpus import FIELDS, inventory, partition
from .long_voice import plateau
from .loss_review import select as select_loss
from .measure import acoustic, tokens
from .paired_voice import lag_features, pair_loss, pitch_movement
from .panel import weekday_cases
from .pause_pairs import PREFIXES, SUFFIXES, gap_ms
from .pitch_training import terminal_periodicity
from .prosody_pairs import terminal_movement
from .short_fact_voice import INDEX
from .timing_data import scripts
from .turn_features import endpoint
from .voice import AcousticRenderer
from .voice_curriculum import rich_items
from .voice_text import phrases, reply
from .voiced_transitions import onset_windows


class VoiceReviewTest(unittest.TestCase):
    def test_confirmation_alignment_preserves_phone_progress_and_trailing_frames(self):
        # Doubling only the first phone must preserve elapsed time after the last phone.
        source = np.array([8, 8])
        target = np.array([16, 8])
        np.testing.assert_array_equal(
            match_frames(np.arange(7), source, target, 10), [1, 3, 5, 6, 7, 8, 9]
        )
        p = np.arange(12)
        np.testing.assert_array_equal(match_frames(p, source, source, len(p)), p)

    def test_phrase_exposure_excludes_words_after_a_factual_value(self):
        from .phrase_exposure import literal_boundaries, replace
        from .teacher import phone_ids

        lexicon = {
            w: [i + 1]
            for i, w in enumerate(
                ("use", "room", "three", "eight", "six", "please", ".")
            )
        }
        text = "Use room three eight six please."
        first, end = literal_boundaries(
            text,
            {"form": "Use room {} please.", "field": "room", "value": "386"},
            lexicon,
        )
        self.assertEqual(phone_ids(text, lexicon)[first:end], [16, 3, 16, 4, 16, 5])
        rows = [{"text": str(i)} for i in range(8)]
        before = list(rows)
        self.assertEqual(replace(rows, {"4": [{"text": text}]}, 1, 47), text)
        self.assertEqual(rows[:4] + rows[5:], before[:4] + before[5:])
        self.assertIsNone(replace(rows, {"5": []}, 2, 47))
        self.assertEqual(rows[5], before[5])

    def test_carrier_manifests_separate_forms_and_values_by_split(self):
        recipe = json.loads(CARRIER_DESIGN.read_text())

        def admitted(split):
            return [
                json.loads(line)
                for line in (INDEX / f"{split}.jsonl").read_text().splitlines()
            ]

        prior = {
            tuple(tokens(row["text"]))
            for split in (
                "train",
                "train-rich",
                "train-clauses",
                "train-intonation",
                "calibration-short-facts",
                "development",
            )
            for row in admitted(split)
        }
        recipe[TRANSFER] = json.loads(PAIRED.read_text())["transfer"]
        recipe[DEPTH_TRANSFER] = json.loads(DEPTH.read_text())["transfer"]
        recipe[LOSS_TRANSFER] = json.loads(LOSS_BALANCE.read_text())["transfer"]
        for split, count in (
            ("train-carriers", 720),
            ("development-carriers", 54),
            (TRANSFER, 36),
            (DEPTH_TRANSFER, 36),
            (LOSS_TRANSFER, 36),
        ):
            group = recipe[split]
            rows = admitted(split)
            texts = {row["text"] for row in rows}
            normalized = {tuple(tokens(text)) for text in texts}
            self.assertEqual(len(rows), count)
            self.assertEqual(len(normalized), count)
            self.assertFalse(prior & normalized)
            prior.update(normalized)
            self.assertEqual(
                {(r["split"], r["language"], r["voice"]) for r in rows},
                {(split, "en", "kokoro-v1.0/af_heart")},
            )
            for field, name in enumerate(FIELDS):
                prefix = ("We open at ", "We close at ", "Please use room ")[field]
                pool = inventory(group["partition"], name)
                for form in group[name]:
                    matching = {
                        value
                        for value in pool
                        if form.format(reply(field, value).removeprefix(prefix))
                        in texts
                    }
                    self.assertEqual(len(matching), group["per_form"])
                    if field < 2:
                        self.assertEqual(
                            sum(int(v[:2]) < 12 for v in matching) * 2, len(matching)
                        )

    def test_loss_selection_uses_only_eligible_challengers(self):
        def row(ok, count, db):
            return {
                "eligible": ok,
                "pitch": {"correct_direction": count},
                "facts": {"median_aligned_mel_db": db},
                "wer": 0.01,
            }

        metrics = {
            "standard": row(True, 16, 1),
            "less-classification": row(False, 15, 2),
            "more-waveform": row(True, 8, 3),
        }
        self.assertEqual(select_loss(metrics), "more-waveform")
        metrics["less-classification"] = row(True, 8, 2)
        self.assertEqual(select_loss(metrics), "less-classification")

    def test_voiced_transition_windows_reject_short_islands_and_stop_after_six(self):
        voice = torch.tensor(
            [0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0], dtype=torch.bool
        )
        starts, windows = onset_windows(voice)
        self.assertEqual(torch.where(starts)[0].tolist(), [5])
        self.assertEqual(torch.where(windows)[0].tolist(), list(range(5, 11)))

    def test_acoustic_depth_follows_own_codes_and_masks_padding(self):
        rng = torch.Generator().manual_seed(28)
        book = torch.randn(3, 12, 4, generator=rng)
        norms = book.square().sum(-1)
        tables = CodeTables(
            torch.randn(12, 4, generator=rng),
            book,
            norms,
            torch.ones(3),
            torch.ones(3),
        )
        projected = torch.randn(2, 4, 4, generator=rng)
        frame = torch.randn(2, 4, 3, generator=rng)
        first = torch.randint(12, (2, 4), generator=rng)
        valid = torch.tensor([[True] * 4, [True, True, False, False]])
        expected = []
        residual = projected.clone()
        for centroids in book:
            idx = torch.cdist(residual, centroids).argmin(-1)
            expected.append(idx)
            residual -= centroids[idx]
        head = DepthHead("conditioned", frame_dim=3, centroid_dim=4, width=8, stages=3)
        expected = torch.stack(expected, dim=1)
        for mode in ("conditioned", "blind"):
            head.mode = mode
            observed = []
            with head.previous.register_forward_pre_hook(
                lambda m, args, seen=observed: seen.append(args[0].detach())
            ):
                actual, loss, embedded = head(
                    frame, projected, first, tables, reference=projected, valid=valid
                )
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.allclose(embedded, projected - residual, atol=1e-6))
            self.assertTrue(observed[0].abs().sum() > 0)
            for k in (1, 2):
                previous = book[k - 1][expected[:, k - 1]].flatten(0, 1)
                wanted = (
                    torch.nn.functional.layer_norm(previous, (4,))
                    if mode == "conditioned"
                    else torch.zeros_like(previous)
                )
                torch.testing.assert_close(observed[k], wanted)
            changed = projected.clone()
            changed[~valid] += 100
            _, masked, _ = head(
                frame, projected, first, tables, reference=changed, valid=valid
            )
            torch.testing.assert_close(masked, loss)
            head.zero_grad()
            loss.backward()
            self.assertGreater(head.correction.weight.grad.abs().sum().item(), 0)

    def test_paired_pitch_loss_detects_reversed_contours_and_ignores_silence(self):
        def tone(hz):
            return 0.25 * torch.sin(2 * torch.pi * torch.arange(5760) * hz / 24000)

        reference = torch.stack(
            [
                torch.cat((tone(180), tone(220), torch.zeros(3840))),
                torch.cat((tone(195), tone(165), torch.zeros(3840))),
            ]
        )
        pitch, voiced = lag_features(reference)
        movement = pitch_movement(pitch, voiced)
        self.assertGreater(movement[0].item(), 0)
        self.assertLess(movement[1].item(), 0)
        contrast = movement.diff().item()
        lengths = torch.tensor([8, 8])
        self.assertEqual(pair_loss(reference, reference, lengths, contrast).item(), 0)
        reversed_pair = reference.flip((0,)).requires_grad_()
        loss = pair_loss(reversed_pair, reference, lengths, contrast)
        self.assertGreater(loss.item(), 1)
        loss.backward()
        self.assertTrue(reversed_pair.grad.isfinite().all())
        self.assertGreater(reversed_pair.grad.abs().sum().item(), 0)
        silence = torch.zeros_like(reference)
        self.assertEqual(pair_loss(reference, silence, lengths, contrast).item(), 0)

    def test_predicted_prefix_retargets_the_later_acoustic_id(self):
        books = torch.tensor([[[0.0], [4.0]], [[0.0], [1.5]]])
        codes = torch.tensor([[[0, 1, 0], [0, 0, 1]]])
        valid = torch.tensor([[True, False]])
        temperature = torch.ones(2, 1, 1)
        truth = torch.tensor([[[4.2, 65.0]]])
        x = torch.tensor([[[1.25, 22.0]]], requires_grad=True)
        # Mimi takes 0 then 1.5 at x=1.25. The teacher took 4 then 0 at x=4.2.
        chosen = torch.tensor([[[0, 1]], [[1, 0]]])
        ce, _, _ = code_objective(
            x, codes, valid, books, temperature, chosen=chosen, reference=truth
        )
        # After the model selects 0, the closest second centroid to 4.2 is 1.5.
        torch.testing.assert_close(
            ce, torch.nn.functional.softplus(torch.tensor([6.0, -1.5])).mean()
        )
        ce.backward()
        self.assertEqual(x.grad[0, 0, 1].item(), 0)
        self.assertLess(x.grad[0, 0, 0].item(), 0)
        matching = codes[:, :, 1:].permute(2, 0, 1)
        with_teacher = code_objective(x, codes, valid, books, temperature)[0]
        with_matching = code_objective(
            x, codes, valid, books, temperature, chosen=matching, reference=truth
        )[0]
        torch.testing.assert_close(with_matching, with_teacher)

    def test_acoustic_loss_uses_each_reference_residual_and_masks_padding(self):
        # Two small acoustic tables with different scales. Stage one removes
        # most of the source vector before the second target is scored.
        books = torch.tensor([[[0.0], [10.0]], [[0.0], [1.0]]])
        codes = torch.tensor([[[0, 1, 0], [1, 0, 1], [0, 1, 1]]])
        projected = torch.tensor([[[10.0, 1.0, 54.0]]], requires_grad=True)
        mask = torch.tensor([[True, True, False]])
        temperature = torch.ones(2, 1, 1)
        ce, level, transition = code_objective(
            projected, codes, mask, books, temperature
        )
        self.assertEqual(float(level.detach()), 0)
        self.assertEqual(float(transition.detach()), 0)
        near = torch.nn.functional.softplus(torch.tensor(-1.0))
        far = torch.nn.functional.softplus(torch.tensor(-80.0))
        torch.testing.assert_close(ce, (near + far) / 2)
        other = codes.clone()
        other[:, :, 0] = 1 - other[:, :, 0]
        changed = code_objective(projected, other, mask, books, temperature)[0]
        torch.testing.assert_close(ce, changed, rtol=0, atol=0)
        (ce + level + transition).backward()
        self.assertTrue(torch.isfinite(projected.grad).all())
        self.assertEqual(float(projected.grad[0, 0, -1]), 0)

    def test_periodicity_objective_measures_voiced_tail_and_ignores_padding(self):
        t = torch.arange(24 * FRAME) / 24000
        target = torch.sin(2 * torch.pi * 200 * t)[None]
        wrong = torch.sin(2 * torch.pi * 280 * t)[None].requires_grad_()
        length = torch.tensor([20])
        self.assertEqual(float(terminal_periodicity(target, target, length)), 0)
        early = target.clone()
        early[:, : 5 * FRAME] = wrong.detach()[:, : 5 * FRAME]
        early[:, 20 * FRAME :] = 0
        self.assertEqual(float(terminal_periodicity(early, target, length)), 0)
        loss = terminal_periodicity(wrong, target, length)
        self.assertGreater(float(loss.detach()), 0.1)
        loss.backward()
        self.assertTrue(torch.isfinite(wrong.grad).all())
        self.assertGreater(float(wrong.grad.abs().sum()), 0)
        self.assertEqual(
            float(
                terminal_periodicity(wrong.detach(), torch.zeros_like(target), length)
            ),
            0,
        )

    def test_terminal_pitch_recovers_a_known_change_with_trailing_silence(self):
        def tone(hz, samples):
            phase = 2 * np.pi * hz * np.arange(samples) / 24000
            return (5000 * np.sin(phase) + 1500 * np.sin(2 * phase)).astype(np.int16)

        for start, end in ((200, 250), (250, 200), (200, 200)):
            pcm = np.concatenate(
                (tone(start, 9600), tone(end, 4080), np.zeros(12000, np.int16))
            )
            self.assertAlmostEqual(
                terminal_movement(pcm), 12 * np.log2(end / start), delta=0.3
            )

    def test_second_turn_matches_streaming_gate(self):
        frames = np.zeros((18, FRAME), dtype=np.int16)
        self.assertIsNone(endpoint(frames, 7 * FRAME))
        frames[[0, 1, 8, 12]] = 2000
        # Three intervening quiet ticks keep the second turn intact.
        self.assertEqual(endpoint(frames, 7 * FRAME), (6, 17))
        self.assertIsNone(endpoint(frames[:16], 7 * FRAME))
        # Four quiet ticks between voiced frames produce two decisions.
        frames[12:14] = frames[[13, 12]]
        self.assertIsNone(endpoint(frames, 7 * FRAME))

    def test_new_timing_weights_start_at_the_original_prediction(self):
        parent = AcousticRenderer(dim=16).eval()
        adapted = AcousticRenderer(dim=16, timing_residual=True).eval()
        adapted.load_state_dict(parent.state_dict(), strict=False)
        phones = torch.tensor([[0, 10, 3, 22, 0]])
        lengths = torch.tensor([phones.size(1)])
        with torch.inference_mode():
            state, old, _ = parent.timings(phones, lengths)
            fixed, new, _ = adapted.timings(phones, lengths)
        torch.testing.assert_close(state, fixed, rtol=0, atol=0)
        torch.testing.assert_close(old, new, rtol=0, atol=0)

    def test_gap_ignores_endpoint_silence_and_counts_an_interior_pause(self):
        on = np.full(12000, 6000, dtype=np.int16)
        off = np.zeros(12000, dtype=np.int16)
        pcm = np.concatenate((off, on, off[:2400], on, off))
        self.assertEqual(gap_ms(pcm, 0.5), 100)
        self.assertEqual(gap_ms(np.concatenate((off, on, off)), 0.5), 0)
        self.assertIsNone(gap_ms(off, 0.5))

    def test_timing_training_and_controls_have_disjoint_scripts(self):
        rows = list(scripts())
        study = {r["text"] for r in rows}
        self.assertEqual(len(rows), len(study))
        probes = {
            a + mark + " " + b + "."
            for a in PREFIXES
            for b in SUFFIXES
            for mark in ("", ",")
        }
        self.assertFalse(
            study & (probes | set(phrases("development")) | set(phrases("test")))
        )

    def test_stability_needs_three_evaluations_and_the_trained_abstention(self):
        row = {
            "median_aligned_mel_db": 2.9,
            "exact": 45,
            "median_f0_contour_correlation": 0.40,
            "abstention_passed": True,
        }
        self.assertFalse(plateau([row, row]))
        self.assertTrue(plateau([row, row, row]))
        for changed in (
            {"median_aligned_mel_db": 2.7},
            {"exact": 48},
            {"median_f0_contour_correlation": 0.5},
            {"abstention_passed": False},
        ):
            self.assertFalse(plateau([row, {**row, **changed}, row]), changed)

    def test_weekday_questions_share_a_source_and_distinguish_exceptions(self):
        from collections import defaultdict

        grouped = defaultdict(dict)
        for _, rule, pack, key in weekday_cases("development"):
            group = grouped[key["site"], key["field"], key["family"]]
            self.assertNotIn(key["day"], group)
            group[key["day"]] = (
                pack.scope,
                key["source"],
                rule,
                key["evidence"]["value"],
            )
        self.assertEqual(len(grouped), 18)
        for days in grouped.values():
            self.assertEqual(len(days), 5)
            self.assertEqual(
                len({(scope, source) for scope, source, _, _ in days.values()}), 1
            )
            defaults = [v for _, _, rule, v in days.values() if rule == "default"]
            self.assertEqual(len(defaults), 2)
            self.assertEqual(len(set(defaults)), 1)
            self.assertEqual(len({v for _, _, _, v in days.values()}), 4)

    def test_normalize_clock_without_losing_a_wrong_time(self):
        intended = tokens("We open at nine ten a.m.")
        self.assertEqual(tokens("We open at 9.10am."), intended)
        self.assertNotEqual(tokens("We open at 9 am."), intended)
        self.assertNotEqual(tokens("We open at 9.10pm."), intended)
        self.assertEqual(tokens("room 210"), tokens("room two one zero"))
        self.assertNotEqual(tokens("room 210"), tokens("room 201"))
        self.assertTrue(tokens("99"))

    def test_quiet_and_noise_do_not_invent_pitch(self):
        self.assertIsNone(acoustic(np.zeros(12000, dtype=np.int16)))
        rng = np.random.default_rng(41)
        for period in (8, 16, 24):
            signal = np.tile(rng.integers(-6000, 6000, period), 800)
            duration, f0 = acoustic(signal)
            self.assertGreater(duration, 0)
            self.assertTrue(np.all(np.isnan(f0) | np.isfinite(f0)))

    def test_enriched_training_does_not_expose_held_out_values_or_scripts(self):
        items = rich_items()
        heldout = set(phrases("development")) | set(phrases("test"))
        self.assertEqual(len(items), 2566)
        self.assertFalse({text for text, _ in items} & heldout)
        self.assertTrue(
            all(value is None or partition(value) == "train" for _, value in items)
        )
