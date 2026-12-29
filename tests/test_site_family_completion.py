import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_family_completion as family


class FamilyCompletionTest(unittest.TestCase):
    def test_separate_compact_and_length_codes(self):
        codes = np.array([[[1], [0], [1]]])
        present = np.array([[False, True, True]])
        joint = family.combine(codes, present)
        self.assertEqual(joint.shape, (1, 6, 5))
        np.testing.assert_array_equal(joint.sum(1), [[2, 1, 0, 1, 1]])
        self.assertFalse(joint[0, 3].any())

    def test_no_proposals_do_not_supply_evidence(self):
        views = family.views(np.zeros((40, 80, 3), "B"), np.empty((0, 6)), [10, 20])
        self.assertIsNone(family.pattern([views]))
        np.testing.assert_array_equal(
            family.evidence(views, np.zeros((11, 35)), [10, 20]), [-1, -1]
        )

    def test_match_both_orientations_and_keep_strongest_per_class(self):
        a = np.zeros((3, 6))
        a[:, 0] = [31, 29, 60]
        patches = np.zeros((3, 11, 35))
        patches[0, 0, 0] = 0.1
        patches[1, -1, -1] = 1
        patches[2, 0, 0] = 0.5
        t = family.pattern([(a, patches)])
        np.testing.assert_allclose(family.evidence((a, patches), t, [30, 60]), [1, 0.5])

    def test_decline_if_validation_cannot_recover_one_class(self):
        train = np.ones((100, 2))
        self.assertIsNone(family.thresholds(train, np.array([[1, -1]])))
        train[:, 0] = 0.6
        np.testing.assert_allclose(
            family.thresholds(train, np.array([[0.9, 0.4]])), [0.6, 0.4]
        )

    def test_single_length_does_not_activate_joint_detector(self):
        with patch.object(family.extent_sets, "modes", return_value=[37]):
            self.assertEqual(
                family.evaluate(([], None, None), object(), []), ([37], None)
            )

    def test_outline_requires_two_distinct_matches_of_same_type(self):
        image = np.zeros((90, 90, 3), "B")
        a = np.array(
            [[30.0, 8.0, 20.0, 25.0, 0.0, 0.0], [30.0, 8.0, 20.0, 60.0, 0.0, 0.0]]
        )
        z = np.ones((2, 11, 35), "f")
        with (
            patch.object(family.extent_sets, "proposals", return_value=a),
            patch.object(family, "views", return_value=(a, z)),
        ):

            def outline():
                return family.repeated_outline(image, [30, 60], z[0], np.ones(2))

            mask = outline()
            self.assertTrue(mask[25, 20] and mask[60, 20])
            self.assertFalse(mask[42, 20])
            a[1, 0] = 60
            self.assertIsNone(outline())
            a[1] = a[0]
            self.assertIsNone(outline())
