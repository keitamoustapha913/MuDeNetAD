import unittest

import numpy as np

from normal_parts import shared_patch_relation as relation


class RelationTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((40, 90, 3), "B")
        self.image[19:22, 16:74, 1] = 180
        left = np.zeros(self.image.shape[:2], bool)
        left[12:29, 5:16] = True
        self.row = relation.body.bodies(left | np.roll(left, 69, axis=1), 10)
        self.pair = relation.measure(self.image, self.row, 50)

    def test_pair_order_preserves_measurements(self):
        other = relation.measure(self.image, self.row[::-1], 50)
        np.testing.assert_array_equal(other.width, self.pair.width[::-1])
        np.testing.assert_array_equal(other.colored, self.pair.colored)
        self.assertAlmostEqual(other.area, self.pair.area)
        np.testing.assert_allclose(other.color, [0, 1, 0])

    def test_coordinates_follow_rotation(self):
        rotated = np.rot90(self.image)
        row = relation.body.bodies(np.rot90(self.row[0][0] | self.row[1][0]), 10)
        other = relation.measure(rotated, row, 50)
        self.assertAlmostEqual(other.span, self.pair.span)
        np.testing.assert_array_equal(other.colored, np.rot90(self.pair.colored))
        np.testing.assert_array_equal(
            relation.missing(other), np.rot90(relation.missing(self.pair))
        )

    def test_empty_gap_is_measurable(self):
        pair = relation.measure(self.image * 0, self.row, 50)
        self.assertEqual(pair.area, 0)
        self.assertTrue(np.isnan(pair.offset).all())
        self.assertFalse(pair.colored.any())
        self.assertTrue(relation.missing(pair)[20, 40])
        self.assertFalse(relation.missing(pair)[20, 10])

    def test_size_warning_only_adds_disagreement(self):
        same = relation.mismatch(self.pair, 16, 2)
        np.testing.assert_array_equal(same, self.pair.colored)
        mask = relation.mismatch(self.pair, 26, 2)
        self.assertTrue(mask[30, 10])
        self.assertFalse(mask[20, 10])

    def test_calibration_does_not_fit_on_validation_targets(self):
        x = np.tile(np.eye(3), (5, 1))
        y = np.tile([[10, 1], [20, 2], [30, 3]], (5, 1)).astype("f")
        p, a = relation.calibration(x, y, 12, 42, False)
        y[12:] += 100
        q, b = relation.calibration(x, y, 12, 42, False)
        np.testing.assert_array_equal(p(x), q(x))
        self.assertTrue((b > a).all())
        np.testing.assert_allclose(p(x[:12]), y[:12], atol=0.1)

    def test_attachment_slice_is_distinct_from_middle(self):
        image = self.image.copy()
        image[:, 18:22] = 0
        image[25:28, 18:22, 1] = 180
        pair = relation.measure(image, self.row, 50)
        self.assertGreater(abs(pair.near[1] - pair.near[0]), 4)
        self.assertLess(abs(pair.offset[1] - pair.offset[0]), 1)

    def test_full_frame_control_keeps_prior_on_absence(self):
        inspect = relation.review([self.image] * 6, [self.row] * 6, 4, 42)
        prior = np.zeros(self.image.shape[:2], bool)
        masks = inspect(self.image, [], prior)
        self.assertTrue(masks["contact"].all())
        self.assertFalse(masks["local_contact"].any())
        self.assertFalse(masks["prior"].any())

    def test_one_body_warning_is_more_specific_than_pair(self):
        a, b = [r[0] for r in self.row]
        self.assertTrue(relation.specific(self.row, a))
        self.assertTrue(relation.specific(self.row, b))
        self.assertFalse(relation.specific(self.row, a | b))
        self.assertFalse(relation.specific(self.row, a & b))
        self.assertFalse(relation.specific(self.row[:1], a))
