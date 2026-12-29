import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.site_exposure import Support
from normal_parts.site_radial_cut import RadialCut, project, responses, simulate, unwrap


class RadialCutTests(unittest.TestCase):
    def test_strip_tracks_center_and_fitted_radius(self):
        y, x = np.indices((240, 240), dtype="f")
        distance = np.hypot(y - 120, x - 120)
        for radius in (32, 64):
            strip = unwrap(distance, (120, 120), radius)
            self.assertEqual(strip.shape, (72, 360))
            np.testing.assert_allclose(strip[24], radius, atol=0.03)

    def test_simulation_has_positive_and_unchanged_examples(self):
        rng = np.random.default_rng(42)
        image = np.full((72, 360, 3), 170, "B")
        edited = []
        for _ in range(20):
            crop, mask = simulate(image, rng)
            edited.append(mask.any())
            self.assertTrue((crop[mask == 0] == 170).all())
            self.assertEqual(mask.any(), (crop < 170).any())
        self.assertEqual(set(edited), {False, True})
        self.assertTrue((image == 170).all())

    def test_narrow_response_suppresses_wide_streaks_at_the_seam(self):
        m = np.zeros((36, 180), "f")
        m[:, [179, 0, 1]] = 1
        m[:, 30:50] = 1
        smooth, narrow = responses(m)[[0, 3]]
        self.assertEqual(smooth[10, 40], 1)
        self.assertEqual(narrow[10, 40], 0)
        self.assertEqual(narrow[10, 0], 1)
        np.testing.assert_array_equal(
            np.roll(narrow, 7, 1), responses(np.roll(m, 7, 1))[3]
        )

    def test_projection_crosses_zero_and_preserves_only_winning_region(self):
        m = np.zeros((36, 180), "f")
        m[4:22, [179, 0, 1]] = 1
        m[6:18, 90] = 1
        score = np.zeros_like(m)
        score[12, 0] = 1
        mask = project((240, 240), (120, 120), 64, m, score)
        self.assertTrue(mask[119:122, 185].all())
        self.assertFalse(mask[:, :120].any())
        self.assertFalse(mask[120, 120])

    def test_review_abstains_without_centers_and_preserves_prior(self):
        prior = np.zeros((96, 96), bool)
        model = RadialCut(Support(prior, 10, 30), None, None)
        with patch("normal_parts.site_radial_cut.centers", return_value=[]) as detect:
            self.assertIs(model.predict(None, prior), prior)
            prior[0, 0] = True
            self.assertIs(model.predict(None, prior), prior)
            detect.assert_called_once()

    def test_full_strip_edits_do_not_change_unmasked_pixels(self):
        rng = np.random.default_rng(83)
        strip = rng.integers(10, 250, (72, 360, 3), dtype="B")
        original = strip.copy()
        for _ in range(10):
            changed, mask = simulate(strip, rng, full=True)
            np.testing.assert_array_equal(changed[mask == 0], original[mask == 0])
        np.testing.assert_array_equal(strip, original)

    def test_learn_chooses_offset_from_validation_edits(self):
        from normal_parts import site_radial_cut as cut

        rows = [np.zeros((72, 360, 3), "B")]
        counts = np.array([1, 0, 1, 1, 5, 3, 2, 2, 1])
        with (
            patch.object(cut.site_exposure, "fit"),
            patch.object(cut.site_exposure, "downsample"),
            patch.object(cut.site_exposure, "discover"),
            patch.object(cut, "strips", return_value=rows),
            patch.object(cut, "fit"),
            patch.object(cut, "fields", return_value=[np.zeros((36, 180), "f")]),
            patch.object(cut, "calibration_hits", return_value=(counts, 9)) as measure,
        ):
            model = RadialCut.learn([], [], 42)
        self.assertEqual(model.offset, 4)
        self.assertIs(measure.call_args.args[1], rows)
        np.testing.assert_array_equal(model.limits, np.zeros(9))
