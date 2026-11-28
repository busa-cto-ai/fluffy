import unittest
from collections import defaultdict

from .passage_context import ARMS, VALUE, passage_cases


class PassageContextTest(unittest.TestCase):
    def test_aligned_reader_starts_identical_and_only_changes_sentence_ranking(self):
        import torch

        from .evidence import SpanPolicy
        from .rule_reader import AlignedRuleReader, RuleReader

        parent = RuleReader(12).eval()
        child = AlignedRuleReader(12).eval()
        missing, extra = child.load_state_dict(parent.state_dict(), strict=False)
        self.assertFalse(extra)
        self.assertEqual(
            set(missing), {k for k, p in child.named_parameters() if p.requires_grad}
        )
        x = torch.randn(2, 6, 12)
        groups = torch.tensor([[0, 0, 1, 1, 2, 2], [0, 0, 1, 1, -1, -1]])
        with torch.inference_mode():
            original = parent.publish(x, groups)
            for a, b in zip(original, child.publish(x, groups), strict=True):
                torch.testing.assert_close(a, b)
            child.alignment[-1].bias[-1].fill_(4)
            loaded = SpanPolicy.from_bundle(
                {
                    "inputs": 12,
                    "sentence_reasoner": True,
                    "aligned_rule_keys": True,
                    "weights": child.state_dict(),
                }
            ).eval()
            revised = loaded.publish(x, groups)
            for a, b in zip(original[1:], revised[1:], strict=True):
                self.assertTrue(torch.equal(a, b))
            torch.testing.assert_close(original[0][:, 0], revised[0][:, 0])
            torch.testing.assert_close(
                original[0][:, 1:, -1] + 4, revised[0][:, 1:, -1]
            )

    def test_reserved_wording_audio_reuses_waveforms_with_opposite_status(self):
        from .status_alignment_audio import cases

        pairs = defaultdict(list)
        for q, _, pack, gold in cases("development"):
            text = pack.docs[gold["source"]]["sections"]["entry"]
            evidence = gold["evidence"]
            if evidence is not None:
                self.assertEqual(text[slice(*evidence["span"])], evidence["value"])
            pairs[q["id"]].append(gold)
        self.assertEqual(len(pairs), 36)
        self.assertEqual(len({tuple(v[0]["markers"]) for v in pairs.values()}), 6)
        supported = 0
        for first, second in pairs.values():
            self.assertEqual(first["source"], second["source"])
            self.assertEqual((first["version"], second["version"]), (401, 402))
            if first["evidence"] is None:
                self.assertIsNone(second["evidence"])
            else:
                supported += 1
                self.assertNotEqual(
                    first["evidence"]["value"], second["evidence"]["value"]
                )
        self.assertEqual(supported, 24)

    def test_complete_replacement_can_omit_a_field_present_in_default(self):
        from .corpus import partition, schedule

        for ep in range(24):
            body, keys = schedule("train", ep, 1, ep % 3, omit_exception_field=True)
            missing_days = [
                [d for d in range(5) if keys[d, f] is None] for f in range(3)
            ]
            self.assertEqual(sum(len(days) == 1 for days in missing_days), 1)
            for f, days in enumerate(missing_days):
                if len(days) == 1:
                    self.assertTrue(
                        any(
                            keys[d, f] and keys[d, f]["rule"] == "default"
                            for d in range(5)
                        )
                    )
            for key in filter(None, keys.values()):
                self.assertEqual(body[slice(*key["span"])], key["value"])
                self.assertEqual(partition(key["value"]), "train")

    def test_reasoner_bundle_reloads_and_masks_padded_sentences(self):
        import torch

        from .evidence import SpanPolicy
        from .rule_reader import RuleReader

        with torch.inference_mode():
            model = RuleReader(12).eval()
            other = SpanPolicy.from_bundle(
                {"inputs": 12, "sentence_reasoner": True, "weights": model.state_dict()}
            ).eval()
            x = torch.randn(2, 5, 12)
            g = torch.tensor([[0, 0, 1, 2, 2], [0, 0, 1, -1, -1]])
            q = torch.eye(5)[None, :1].expand(2, -1, -1)
            f = torch.eye(3)[None, :1].expand(2, -1, -1)
            scores = model(model.publish(x, g), q, f)[0]
            torch.testing.assert_close(other(other.publish(x, g), q, f)[0], scores)
            self.assertTrue(scores.isfinite().all())
            self.assertLess(scores[1, 0, 3].item(), -9999)
            self.assertTrue((scores[:, :, 0] > -9999).all())

    def test_answerability_reuses_each_recording_across_two_revisions(self):
        from .passage_context import answerability_cases

        by_question = defaultdict(list)
        for row, arm, pack, key in answerability_cases("development"):
            document = pack.docs[key["source"]]
            evidence = key["evidence"]
            if arm.startswith("supported"):
                self.assertEqual(
                    document["sections"]["entry"][slice(*evidence["span"])],
                    evidence["value"],
                )
            else:
                self.assertIsNone(evidence)
            self.assertEqual(key["version"], document["version"])
            by_question[row["id"]].append((arm, key["source"], key["version"]))
        self.assertEqual(len(by_question), 36)
        self.assertEqual(
            sum(rows[0][0] == "missing_first" for rows in by_question.values()), 12
        )
        for first, second in by_question.values():
            self.assertEqual(first[0].replace("_first", "_second"), second[0])
            self.assertEqual(first[1], second[1])
            self.assertEqual((first[2], second[2]), (301, 302))

    def test_matched_revisions(self):
        by_question = defaultdict(dict)
        by_identity = defaultdict(set)
        for question, arm, pack, key in passage_cases("development"):
            doc = pack.docs[key["source"]]
            body = doc["sections"]["entry"]
            self.assertLessEqual(len(body.encode()), 4096)
            by_identity[pack.scope, doc["id"], doc["version"]].add(body)
            by_question[question["id"]][arm] = (
                body,
                key,
                [(d["id"], d["title"], d["preview"]) for d in pack.docs.values()],
            )
        self.assertEqual(len(by_question), 45)
        self.assertEqual(len(by_identity), 9 * len(ARMS))
        self.assertTrue(all(len(bodies) == 1 for bodies in by_identity.values()))
        for arms in by_question.values():
            self.assertEqual(arms.keys(), ARMS.keys())
            original, base_key, directory = arms["current_only"]
            old_values = set(VALUE.findall(original))
            for arm, (body, key, candidates) in arms.items():
                self.assertEqual(directory, candidates)
                if arm == "history_only":
                    self.assertIsNone(key["evidence"])
                    self.assertFalse(old_values & set(VALUE.findall(body)))
                    continue
                self.assertEqual(body[slice(*key["current_range"])], original)
                data = key["evidence"]
                self.assertEqual(
                    body[slice(*data["span"])], base_key["evidence"]["value"]
                )
                stale = body.replace(original, "")
                self.assertFalse(old_values & set(VALUE.findall(stale)))
                n, position = ARMS[arm]
                self.assertEqual(
                    len(VALUE.findall(stale)), 0 if position == "neutral" else 3 * n
                )
            for arm in ("fourteen_after", "fourteen_before", "fourteen_split"):
                self.assertEqual(
                    arms[arm][0].replace(original, "").split(),
                    arms["history_only"][0].split(),
                )

    def test_status_is_only_textual_edit(self):
        from .passage_context import status_cases

        grouped = defaultdict(dict)
        for row, arm, pack, key in status_cases("development"):
            text = pack.docs[key["source"]]["sections"]["entry"]
            evidence = key["evidence"]
            self.assertEqual(text[slice(*evidence["span"])], evidence["value"])
            grouped[row["id"]][arm] = (text, evidence["value"])
        self.assertEqual(len(grouped), 45)
        for group in grouped.values():
            (a, v), (b, w) = group["first_current"], group["second_current"]
            self.assertNotEqual(v, w)
            self.assertEqual(a.count("Current:"), 4)
            self.assertEqual(a.count("Superseded:"), 4)
            swapped = (
                a.replace("Current:", "TEMP:")
                .replace("Superseded:", "Current:")
                .replace("TEMP:", "Superseded:")
            )
            self.assertEqual(swapped, b)

    def test_filtered_reader_preserves_unmasked_scores_and_null(self):
        import torch

        from .evidence import SpanPolicy, span_loss

        torch.manual_seed(41)
        base = SpanPolicy(8)
        gate = SpanPolicy(8, applicability=True)
        gate.load_state_dict(base.state_dict(), strict=False)
        x = torch.randn(1, 5, 8)
        groups = torch.tensor([[0, 0, 0, 1, 1]])
        with torch.no_grad():
            gate.superseded.weight.zero_()
            gate.superseded.bias.fill_(-1)
            for old, new in zip(
                base.publish(x, groups), gate.publish(x, groups), strict=True
            ):
                self.assertTrue(torch.equal(old, new))
            gate.superseded.bias.fill_(1)
        day, field = torch.eye(5)[None, :1], torch.eye(3)[None, :1]
        bank = gate.publish(x, groups)
        self.assertIsNone(
            gate.extract(bank, day, field, "hello", [(i, i + 1) for i in range(5)])
        )
        loss = span_loss(gate, x, groups, torch.full((1, 1, 3), -1), day, field)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_paced_history_and_restore(self):
        from .passage_context import live_context_profiles

        scenes = live_context_profiles()
        self.assertEqual(
            list(scenes), ["fourteen_before", "history_only", "fourteen_after"]
        )
        keys = [gold for _, gold in scenes.values()]
        self.assertEqual([k["version"] for k in keys], [201, 202, 203])
        self.assertEqual(len({k["source"] for k in keys}), 1)
        self.assertIsNone(keys[1]["evidence"])
        self.assertEqual(keys[0]["evidence"]["value"], keys[2]["evidence"]["value"])
        self.assertGreater(
            keys[0]["evidence"]["span"][0], keys[2]["evidence"]["span"][0]
        )
        from types import SimpleNamespace

        from src.context import Ledger, Role

        first = next(iter(scenes.values()))[0]
        ledger = Ledger(first, SimpleNamespace(records=1), Role(1, "", ""))
        for pack, key in scenes.values():
            self.assertEqual(pack.docs[key["source"]]["version"], key["version"])
            ledger.replace_pack(pack)
        with self.assertRaisesRegex(ValueError, "newer version"):
            ledger.replace_pack(first)

    def test_held_out_status_language_and_suffix_offsets(self):
        import json

        from .corpus import ROOT, schedule
        from .passage_context import status_pair

        data = json.loads((ROOT / "data/passage-status-language.json").read_text())
        train_words = set(data["current"] + data["obsolete"])
        self.assertFalse(
            train_words.intersection(s for pair in data["transfer"] for s in pair)
        )
        original, keys = schedule("development", 60001, 1, 1)
        for suffix in (False, True):
            values = []
            for body, gold, excluded in status_pair(
                "development",
                60001,
                original,
                keys,
                markers=data["transfer"][0],
                suffix=suffix,
            ):
                self.assertEqual(len(excluded), 4)
                for evidence in (k for k in gold.values() if k):
                    a, b = evidence["span"]
                    self.assertEqual(body[a:b], evidence["value"])
                    self.assertFalse(any(lo <= a < hi for lo, hi in excluded))
                values.append({slot: k["value"] for slot, k in gold.items() if k})
            self.assertTrue(all(values[0][slot] != v for slot, v in values[1].items()))
