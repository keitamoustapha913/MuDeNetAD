import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import shared_specialist as s


class SpecialistTests(unittest.TestCase):
    def test_limit_for_each_role_ignores_outside_crop(self):
        maps = np.zeros((4, 48, 48), "f")
        maps[:, :3, :3] = 500
        maps[:, 18:26, 18:26] = np.array([2, 4, 3, 1])[:, None, None]
        labels = np.array([0, 1, 0, 1])
        threshold = s.limits(maps, labels)
        np.testing.assert_array_equal(threshold, [3, 4])
        z = s.residual(maps, labels, threshold)
        np.testing.assert_array_equal(z[:, 20, 20], [-1, 0, 0, -3])

    def test_role_numbering_is_arbitrary(self):
        scores = np.arange(4 * 48 * 48).reshape(4, 48, 48).astype("f")
        labels = np.array([0, 1, 1, 0])

        def evaluate(y):
            return s.residual(scores, y, s.limits(scores, y))

        np.testing.assert_array_equal(evaluate(labels), evaluate(1 - labels))

    def test_route_each_crop_to_its_own_network(self):
        def fake(net, bank, count):
            return np.full((len(bank), count, 48, 48), net)

        with patch.object(s.dep, "fields", side_effect=fake) as fields:
            z = s.specialist_fields([5, 8], np.zeros(3), np.array([1, 0, 1]))
            np.testing.assert_array_equal(z[:, 0, 0], [8, 5, 8])
            fields.reset_mock()
            s.specialist_fields([5, 8], np.zeros(3), np.ones(3, int))
            self.assertEqual(fields.call_count, 1)

    def test_inconsistent_validation_inventory_stops_fit(self):
        bank = np.zeros((6, 96, 96, 3), "B")
        with (
            patch.object(s, "balance"),
            patch.object(
                s,
                "roles",
                side_effect=[np.array([0, 1, 1] * 2), np.array([0, 0, 1] * 2)],
            ),
            patch.object(s.dep.injury, "fit") as fit,
        ):
            self.assertIsNone(s.Group.learn(None, (3, 29), bank, bank, 42))
            fit.assert_not_called()

    def test_preserve_nonempty_masks(self):
        prior = Mock()
        mask = np.eye(3, dtype=bool)
        prior.predict.return_value = mask
        specialist = Mock()
        self.assertIs(s.SpecialistReview(prior, specialist).predict(None), mask)
        specialist.options.assert_not_called()

    def test_choose_calibrated_mask(self):
        prior = Mock()
        mask = np.eye(3, dtype=bool)
        prior.predict.return_value = np.zeros_like(mask)
        specialist = Mock()
        specialist.options.return_value = [("global", ~mask), ("special", mask)]
        self.assertIs(s.SpecialistReview(prior, specialist).predict(None), mask)

    def test_empty_training_abstains(self):
        self.assertIsNone(s.Specialist.learn([], [], 42))

    def test_exact_validation_peak_never_alarms(self):
        maps = np.random.default_rng(42).standard_normal((12, 48, 48)).astype("f")
        labels = np.arange(len(maps)) % 2
        threshold = s.limits(maps, labels)
        self.assertFalse(s.accepted(maps, labels, threshold))
        self.assertTrue(s.accepted(maps + 2, labels, threshold))

    def test_only_previously_missed_damage_is_updated(self):
        from normal_parts.shared_specialist_report import previous, selected

        for seed in (42, 7):
            before = previous(seed)
            after = selected(seed)
            changed = []
            for product, records in before.items():
                self.assertEqual(records.keys(), after[product].keys())
                for key, counts in records.items():
                    new = after[product][key]
                    if new == counts:
                        continue
                    self.assertEqual(product, "breakfast_box")
                    self.assertTrue(key.startswith("structural_anomalies/"))
                    self.assertEqual(counts[2], 0)
                    self.assertGreater(new[1], 0)
                    changed.append(key)
            self.assertEqual(len(changed), 3)
