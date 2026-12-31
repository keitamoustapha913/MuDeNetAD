import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import live_texture as texture


class TextureTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((32, 32, 3), "B")
        self.empty = np.zeros((32, 32), bool)
        self.core = self.empty.copy()
        self.core[:4, :4] = True

    def test_skip_without_moving_inventory(self):
        with patch.object(texture.surround, "geometry", return_value=None):
            self.assertIsNone(texture.fit_texture([], [], 42))

    def test_too_few_texture_examples(self):
        with patch.object(texture.pitch, "describe", return_value=[]):
            self.assertIsNone(texture.fit_pattern([self.empty], [], None, None))

    def test_end_must_exceed_calibration_and_select_one_side(self):
        with (
            patch.object(texture.ends, "strips", return_value=[]),
            patch.object(texture.ends, "fit_ends", return_value=True),
            patch.object(texture.ends, "locate", side_effect=[(2,), None, (2,), (3,)]),
            patch.object(texture.ends, "masks", return_value=(self.core, ~self.empty)),
        ):
            predict = texture.fit_ends([], [self.empty] * 2, None, None, None, 42)
            self.assertIsNone(predict(self.empty))
            self.assertIs(predict(self.empty), self.core)

    def test_protect_large_prior_and_extra_landmarks(self):
        def points(extra):
            return np.array([[10, 10, 0.8], [5, 5, extra]])

        with (
            patch.object(texture.surround, "train_inventory") as fit,
            patch.object(texture.surround, "match", return_value=[(0.7,)]),
            patch.object(texture.support, "support", return_value=120),
            patch.object(texture.surround.debris, "detailprob", return_value=None),
            patch.object(
                texture.support,
                "residual",
                side_effect=[self.empty, self.core, self.core, self.core],
            ),
        ):
            locate = Mock(side_effect=[points(v) for v in (0.4, 0.5, 0.4, 0.3)])
            fit.return_value = (100, None, None, None, None, locate, None, {42: None})
            predict = texture.fit_support(None, [self.image], 42)
            self.assertIs(predict(self.image, self.empty), self.empty)
            large = ~self.empty
            self.assertIs(predict(self.image, large), large)
            self.assertIs(predict(self.image, self.empty), self.core)
