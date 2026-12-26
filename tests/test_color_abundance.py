from unittest import TestCase

import numpy as np

from normal_parts.color_abundance import (
    Abundance,
    RelativeAbundance,
    codes,
    grow,
    spectrum,
)


class ColorTests(TestCase):
    def test_spectrum_uses_one_count_per_pixel_in_matching_neighborhood(self):
        image = np.full((17, 17, 3), 150, np.uint8)
        index = codes(image)
        self.assertAlmostEqual(spectrum(index)[index[0, 0]], 17, places=4)
        self.assertEqual(len(np.unique(index)), 1)

    def test_growth_requires_connected_peak(self):
        score = np.array([[4, 2, 0, 2], [0, 2, 0, 2]], np.float32)
        np.testing.assert_array_equal(
            grow(score, 3, 0.5),
            [[True, True, False, False], [False, True, False, False]],
        )
        self.assertIsNone(grow(score, 4, 0.5))

    def test_training_images_cannot_exceed_own_color_maxima(self):
        images = np.random.default_rng(42).integers(
            0, 256, (3, 32, 32, 3), dtype=np.uint8
        )
        for cls in (Abundance, RelativeAbundance):
            detector = cls.learn(images[:2], images[2:])
            for image in images:
                self.assertEqual(detector.masks(image), {})

    def test_require_three_scales_and_conservative_size(self):
        from normal_parts.abundance_inspector import choose

        self.assertIsNone(choose(100, [40, 35, 0]))
        self.assertIsNone(choose(100, [10, 50, 70]))
        self.assertIsNone(choose(100, [110, 30, 70]))
        self.assertEqual(choose(100, [10, 35, 70]), 2)
        self.assertEqual(choose(0, [10, 35, 70]), 1)

    def test_other_routes_are_unchanged(self):
        from unittest.mock import Mock, patch

        from normal_parts.abundance_inspector import AbundanceInspector

        prior = Mock(route="context")
        with patch("normal_parts.abundance_inspector.learn", return_value=prior):
            model = AbundanceInspector.learn([], [], 7)
        self.assertIs(model.predict(None), prior.predict.return_value)
