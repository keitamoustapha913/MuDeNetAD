import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.shared_fragment_extent import Ranker, difference, example
from normal_parts.shared_fragment_match import (
    Appearance,
    Joint,
    Spatial,
    nearby,
    nearest,
    practice,
)
from normal_parts.shared_fragment_match_report import Comparison, subset


class FragmentMatchTests(unittest.TestCase):
    def setUp(self):
        self.images = np.random.default_rng(42).integers(
            256, size=(16, 64, 64, 3), dtype=np.uint8
        )

    def test_one_pixel_motion_is_explained_but_two_are_not(self):
        ref = np.zeros((6, 6, 3), "f")
        ref[2, 2] = 64
        query = np.zeros_like(ref)
        query[3, 3] = 64
        query[4, 4] = 64
        field = nearby(query, ref)
        self.assertEqual(field[3, 3], 0)
        self.assertGreater(field[4, 4], 1)

    def test_spatial_search_does_not_wrap_or_mix_channels(self):
        ref = np.zeros((5, 5, 3), "f")
        ref[:, -1] = 64
        ref[0, 0, 0] = 64
        ref[1, 1, 1:] = 64
        query = np.full_like(ref, 64)
        self.assertEqual(nearby(query, ref)[0, 0], 1)
        self.assertGreater(nearby(query, ref)[3, 0], 1)

    def test_appearance_accepts_one_complete_reference_color(self):
        refs = np.zeros((2, 2, 2, 3), "f")
        refs[0, :, :, 0] = 64
        refs[1, :, :, 1:] = 64
        self.assertTrue((nearest(np.full_like(refs[0], 64), refs) == 1).all())
        self.assertTrue((nearest(refs[1], refs) == 0).all())

    def test_joint_contains_original_field(self):
        fields = Joint.compare(self.images[0], self.images[1:])
        np.testing.assert_array_equal(
            fields[0], difference(self.images[0], self.images[1:])
        )
        self.assertTrue((fields[2] <= fields[0] + 1e-5).all())

    def test_feature_slices_reproduce_independent_examples(self):
        for irregular in (False, True):

            def make(method, irregular=irregular):
                return practice(
                    method, self.images, np.random.default_rng(42), irregular=irregular
                )

            joint = make(Joint)
            self.assertEqual(joint[0].shape, (19, 36))
            for method in (Ranker, Appearance, Spatial):
                for actual, expected in zip(
                    subset(joint, method), make(method), strict=True
                ):
                    np.testing.assert_array_equal(actual, expected)

    def test_validation_donor_does_not_enter_reference_search(self):
        def observe(c, refs):
            self.assertTrue((refs == 0).all())
            return c

        blank = np.zeros_like(self.images)
        field, _, _ = example(
            blank,
            np.random.default_rng(7),
            blank[0],
            irregular=True,
            compare=observe,
            donor_image=np.full_like(blank[0], 255),
        )
        self.assertGreater(field.max(), 0)

    def test_single_validation_photo_cannot_supply_an_independent_donor(self):
        with self.assertRaises(ValueError):
            Comparison.challenge(None, None, 7, self.images, self.images[:1])

    def test_live_choice_projects_the_spatial_candidate(self):
        image = np.zeros((160, 160, 3), np.uint8)
        image[60:100, 60:100] = 150
        bank = np.zeros((3, 80, 80, 3), np.uint8)
        warning = np.zeros(image.shape[:2], bool)
        warning[70:90, 70:90] = True
        with (
            patch.object(Joint, "choose", return_value=14),
            patch.object(Spatial, "choose", return_value=2),
        ):
            a = Joint(None, 0).options(image, bank, warning)["learned"]
            b = Spatial(None, 0).options(image, bank, warning)["learned"]
        np.testing.assert_array_equal(a, b)
        self.assertGreater(a.sum(), warning.sum())
