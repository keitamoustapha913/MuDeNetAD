import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import site_repeated_surface as surface


class SurfaceTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((12, 16, 3), 75, "B")
        self.mask = np.zeros((12, 16), bool)
        self.mask[3:8, 5:7] = True
        self.wave = Mock(dim_limit=2)
        self.wave.model.limit = 3
        self.wave.model.brightness = 70
        self.wave.model.max_median = 80
        self.wave.model.segment.return_value = self.mask

    def options(self, score):
        self.wave.model.response.return_value = score, (5, 3), None
        return surface.wave_options(self.image, self.wave, 100)[0]

    def test_strong_response_can_recover_a_brighter_object(self):
        self.assertEqual(set(self.options(3.2)), {"wave"})
        self.image.fill(90)
        self.assertEqual(self.options(4.5), {})
        self.assertEqual(set(self.options(5)), {"conditional", "combined_surface"})

    def test_weak_response_needs_dim_surface(self):
        self.assertEqual(self.options(2.5), {})
        self.image.fill(60)
        self.assertEqual(set(self.options(2.5)), {"conditional", "combined_surface"})
        self.assertEqual(self.options(2), {})

    def test_keep_existing_warnings(self):
        prior = [(False, True, 300, 200, 100)]
        result = surface.compare(
            [self.image], prior, [self.mask], None, self.wave, None, 100, None
        )
        self.wave.model.response.assert_not_called()
        for key in surface.METHODS:
            self.assertEqual(result[key], prior)

    def test_on_part_damage_takes_priority(self):
        self.options(5)
        pitch = Mock()
        empty = np.zeros_like(self.mask)
        pitch.options.return_value = [empty, empty, ~self.mask]
        result = surface.proposals(self.image, pitch, self.wave, None, 100, None)
        np.testing.assert_array_equal(result["completed"], ~self.mask)

    def test_completion_cannot_erase_original(self):
        with patch.object(
            surface.site_dim_mask,
            "probability",
            return_value=np.zeros_like(self.mask, dtype="f"),
        ):
            np.testing.assert_array_equal(
                surface.complete(self.image, self.mask, (None, 0.4)), self.mask
            )

    def test_no_inventory_needs_no_data(self):
        rows = [(True, False, 0, 0, 0)]
        result = surface.extend(None, {42: {"geometric": rows}}, {})
        for key in surface.METHODS:
            self.assertEqual(result[42][key], rows)

    def test_strong_large_response_passes_independent_area_check(self):
        self.options(3.2)
        self.image.fill(90)
        masks, _ = surface.wave_options(self.image, self.wave, 9)
        self.assertEqual(set(masks), {"combined_surface"})
        self.assertFalse(surface.wave_options(self.image, self.wave, 10)[0])

    def test_growth_requires_connection_and_support(self):
        addition = np.zeros_like(self.mask)
        addition[4, 7:9] = True
        addition[10, 12] = True
        logits = np.zeros_like(addition, dtype="f")
        logits[4, 8] = -5
        grown = surface.grow(self.mask, addition, logits, -3)
        self.assertTrue(grown[4, 7])
        self.assertFalse(grown[4, 8])
        self.assertFalse(grown[10, 12])
        self.assertTrue(grown[self.mask].all())

    def test_calibration_keeps_original_when_all_scores_tie(self):
        self.assertIsNone(surface.calibrate(self.wave, (None, 0.4), []))
