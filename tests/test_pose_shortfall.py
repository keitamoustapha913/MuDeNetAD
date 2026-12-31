import unittest

import numpy as np

from normal_parts import pose_shortfall as ps
from normal_parts import pose_shortfall_results as results


class PoseShortfall(unittest.TestCase):
    def setUp(self):
        def part(y):
            return 0, 1.0, np.array([5, y]), np.array([1, 0]), None

        self.row = {s: [part(7), part(18)] for s in ps.SEEDS}
        self.sizes = np.array([20, 28])
        self.image = np.zeros((24, 32, 3), np.uint8)
        self.image[9:11, 10:13] = 255
        self.blank = np.zeros(self.image.shape[:2], bool)
        self.fit = ps.fit_counts(
            [self.row], [self.row], self.sizes, 3, self.blank.shape
        )

    def test_support_follows_observations_and_excludes_foreground(self):
        mask = ps.infer({42: [], 7: []}, self.fit, self.image, self.blank, 42)
        self.assertTrue(mask[12, 12])
        self.assertFalse(mask[9, 11])
        self.assertFalse(mask[0, 0])

    def test_healthy_floor_requires_both_and_respects_prior(self):
        row = {42: [], 7: self.row[7]}
        self.assertIs(ps.infer(row, self.fit, self.image, self.blank, 42), self.blank)
        previous = ~self.blank
        self.assertIs(ps.infer({}, self.fit, None, previous, 7), previous)
        self.assertIsNone(
            ps.fit_counts([self.row], [row], self.sizes, 3, self.blank.shape)
        )

    def test_replay_compares_alarms_and_consensus(self):
        self.items = {"x": (10, [[0, 0]])}
        masks = [[10, 5, 8], [10, 6, 9], [10, 6, 8]]
        data = {
            "training": [[2, 2]],
            "validation": [[2, 2]],
            "test": {"x": [[1, 2], {"42": masks}]},
        }
        opts = results.compare(self.items, data, 42)["x"][1]
        self.assertEqual(opts[1], [6, 8])
        self.assertEqual(opts[-1], [0, 0])
        data["test"]["x"] = [[1, 1], {"42": masks, "7": masks}]
        self.assertEqual(results.compare(self.items, data, 7)["x"][1][-1], [6, 8])
        self.items["x"] = (10, [[2, 2]])
        self.assertEqual(results.compare(self.items, data, 7)["x"][1][-1], [2, 2])
        del data["test"]["x"][1]["7"]
        with self.assertRaises(ValueError):
            results.compare(self.items, data, 7)

    def test_reject_invalid_counts(self):
        for x in ([], [[1]], [[2, 4]], [[0.1, 2]]):
            with self.assertRaises(ValueError):
                results.counts(x)

    def test_ineligible_products_keep_previous(self):
        items = {"x": (12, [[4, 7]])}
        self.assertEqual(results.compare(items, None, 42)["x"][1], [[4, 7]] * 5)

    def test_live_predictor_checks_agreement_only_on_empty_masks(self):
        def observe(image):
            self.assertIs(image, self.image)
            return {42: [], 7: []}

        inspect = ps.predictor((observe, self.fit, [], []), 7)
        prior = ~self.blank
        self.assertIs(inspect(None, prior), prior)
        self.assertTrue(inspect(self.image, self.blank)[12, 12])

    def test_no_stable_sizes_means_no_inspection(self):
        self.assertIsNone(ps.learn_prepared(None, []))
        self.assertIs(ps.predictor(None, 42)(self.image, self.blank), self.blank)

    def test_larger_inventory_in_replay(self):
        masks = [[10, 5, 8], [10, 6, 9], [10, 6, 8]]
        data = {
            "training": [[4, 4]],
            "validation": [[4, 4]],
            "test": {"x": [[3, 3], {"42": masks, "7": masks}]},
            "count_limit": 5,
        }
        items = {"x": (10, [[0, 0]])}
        self.assertEqual(results.compare(items, data, 42)["x"][1][-1], [6, 8])
        for bad in [2, True, 4.5, 3]:
            with self.assertRaises(ValueError):
                results.compare(items, {**data, "count_limit": bad}, 42)

    def test_repeated_identical_parts_are_eligible_without_a_pair_of_lengths(self):
        from normal_parts.length_continuity import prepare_sample
        from normal_parts.pose_transfer import render

        images = [render(i, (102, 102)) for i in range(32)]
        self.assertIsNone(prepare_sample(images))
        data = prepare_sample(images, paired=False)
        self.assertEqual(len(data[2]), 1)
        self.assertTrue(all(labels == [0, 0] for labels in data[3]))
