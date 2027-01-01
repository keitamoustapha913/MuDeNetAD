import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import shared_surplus as s


class SurplusTests(unittest.TestCase):
    def setUp(self):
        self.sizes = np.array([20, 40])
        self.rows = np.array(
            [
                [1, 0, 20, 20, 0],
                [0.9, 0, 21, 20, 0],
                [0.8, 1, 45, 40, 90],
                [0.7, 0, 20, 60, 180],
            ]
        )
        self.temps = [np.zeros((13, n + 5), "f") for n in self.sizes]
        for t in self.temps:
            t[4:9, 2:-2] = 100

    def test_inventory_learns_repeated_lengths(self):
        rows = np.array(
            [
                [n, 5, x, 20, 0, i]
                for n, x in [(20, 20), (20, 50), (40, 90)]
                for i in range(3)
            ]
        )
        empty = rows[:0]
        np.testing.assert_array_equal(
            s.inventory([rows, rows, empty], self.sizes), [2, 1]
        )
        self.assertIsNone(s.inventory([rows, empty], self.sizes))

    def test_nonmaximum_suppression(self):
        keep = s.rankset((self.rows, None), None, self.sizes, 5, 3)
        np.testing.assert_array_equal(keep, self.rows[[0, 2, 3]])

    def test_only_surplus_family_is_painted(self):
        mask = s.projectrows(self.rows[[0, 2, 3]], self.temps, [1, 1], 5, (80, 80))
        self.assertTrue(mask[20, 20] and mask[60, 20])
        self.assertFalse(mask[40, 45])
        self.assertFalse(
            s.projectrows(self.rows[[0, 2, 3]], self.temps, [2, 1], 5, (80, 80)).any()
        )

    def test_teacher_requires_identity_and_direction(self):
        pair = np.array([[[10, 20], [30, 20]], [[45, 20], [45, 60]]])
        rows = self.rows.copy()
        rows[1, 1] = 1
        rows[3, 3] = 20
        np.testing.assert_array_equal(
            s.examples(pair, rows, self.sizes, 5), [True, False, True, False]
        )

    def test_low_mass_keeps_prior_and_skips_scan(self):
        model = s.Surplus(
            Mock(span=5), 1, self.sizes, self.temps, np.array([1, 1]), Mock()
        )
        prior = Mock()
        image = np.zeros((80, 80, 3), "B")
        with (
            patch.object(s, "mass", return_value=1),
            patch.object(s, "candidates") as scan,
        ):
            self.assertIs(
                s.SurplusReview(prior, model).predict(image), prior.predict.return_value
            )
            scan.assert_not_called()

    def test_empty_candidates(self):
        rows = self.rows[:0]
        self.assertEqual(
            s.rankset((rows, None), Mock(), self.sizes, 5, 3).shape, (0, 5)
        )

    def test_uninformative_examples_abstain(self):
        self.assertIsNone(
            s.verifier([(np.zeros((1, 13, 39), "f"), np.array([False]))], 42)
        )

    def test_archived_improvements_only_on_logical_photos(self):
        from normal_parts.shared_surplus_report import previous, selected

        for seed, count in [(42, 6), (7, 8)]:
            old = previous(seed)
            new = selected(seed)
            changed = 0
            for product, records in old.items():
                self.assertEqual(records.keys(), new[product].keys())
                for key, before in records.items():
                    after = new[product][key]
                    if after == before:
                        continue
                    self.assertEqual(product, "screw_bag")
                    self.assertTrue(key.startswith("logical_anomalies/"))
                    self.assertGreater(
                        after[1] * sum(before[::2]), before[1] * sum(after[::2])
                    )
                    changed += 1
            self.assertEqual(changed, count)
