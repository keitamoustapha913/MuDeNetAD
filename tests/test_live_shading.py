import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import live_shading as shading


class ShadingTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.ones((32, 32), bool)
        self.image = np.zeros((32, 32, 3), np.uint8)
        self.empty = np.zeros_like(self.mask)

    def test_skip_when_no_repeated_material_is_learned(self):
        with patch.object(shading.blemish, "region", return_value=None):
            self.assertIsNone(shading.fit([], [], 42))

    def fit(self):
        with (
            patch.object(shading.blemish, "region", return_value=self.mask),
            patch.object(shading.blemish, "learn") as train,
            patch.object(shading.blemish, "field", return_value=self.empty.astype("f")),
        ):
            model = shading.fit([], [self.image], 7)
        self.assertEqual([call.args[2] for call in train.call_args_list], [7, 7, 91])
        return model

    def test_preserve_existing_warning(self):
        self.assertIs(self.fit()(self.image, self.mask), self.mask)

    def test_use_shared_location_first(self):
        model = self.fit()
        with (
            patch.object(shading.surface_agreement, "responses"),
            patch.object(shading.surface_agreement, "localize", return_value=self.mask),
            patch.object(shading.surface_indent, "layers") as fallback,
        ):
            self.assertIs(model(self.image, self.empty), self.mask)
            fallback.assert_not_called()

    def test_fallback_uses_tight_texture_outline(self):
        model = self.fit()
        with (
            patch.object(shading.surface_agreement, "responses"),
            patch.object(
                shading.surface_agreement, "localize", return_value=self.empty
            ),
            patch.object(shading.surface_indent, "layers"),
            patch.object(
                shading.surface_indent,
                "candidates",
                return_value=[None, [self.mask, self.empty]],
            ),
        ):
            self.assertIs(model(self.image, self.empty), self.mask)
