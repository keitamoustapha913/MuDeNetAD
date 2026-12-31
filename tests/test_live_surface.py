import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import live_surface as surface


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((32, 32, 3), "B")
        self.empty = np.zeros((32, 32), bool)
        self.region = self.empty.copy()
        self.region[:10, :10] = True

    def test_inactive_visibility_retains_existing_mask(self):
        color = Mock()
        model = surface.Surface(lambda im: None, None, color)
        self.assertIs(model.predict(self.image, self.region), self.region)
        color.assert_not_called()

    def test_residual_sees_visible_mask_and_preempts_color(self):
        color = Mock()
        residue = Mock(return_value=self.region)
        model = surface.Surface(lambda im: self.region, residue, color)
        self.assertIs(model.predict(self.image, self.empty), self.region)
        self.assertIs(residue.call_args.args[1], self.region)
        color.assert_not_called()

    def test_validation_maximum_and_density_guard(self):
        def proposal(base, direct):
            return (base, self.region), (direct, self.region), (base, self.region)

        with (
            patch.object(surface.tint, "palette", return_value=np.zeros(64**3, "f")),
            patch.object(
                surface.tint,
                "options",
                side_effect=[
                    proposal(15, 1),
                    proposal(20, 10),
                    proposal(20, 20),
                    proposal(21, 11),
                    proposal(21, 12),
                    proposal(31, 0),
                ],
            ),
        ):
            model = surface.colors([self.image], [self.image] * 2, 42)
            for expected in [self.empty, self.empty, self.region, self.region]:
                self.assertIs(model(self.image, self.empty), expected)

    def test_no_inventory_on_uniform_photos(self):
        self.assertIsNone(surface.visibility([], [], None))
        with patch.object(surface.surround, "geometry", return_value=None):
            self.assertIsNone(surface.residue([], [], 42))
