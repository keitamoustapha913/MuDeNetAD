import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.site_strip import Strip, outline, pairs, synth


class StripTests(unittest.TestCase):
    def setUp(self):
        self.im = np.full((160, 240, 3), 40, "B")
        self.box = (0, 0, 240, 160)
        self.prior = np.zeros(self.im.shape[:2], bool)
        self.row = np.array([50, 80, 170, 80, 6.0])
        self.model = Mock(return_value=np.array([3.0]))
        self.check = Strip(self.box, 20, self.model, 1.0, 4.0)

    def test_blank_photo_has_no_pairs(self):
        f, p = pairs(self.im, self.box)
        self.assertEqual(f.shape, (0, 6))
        self.assertEqual(p.shape, (0, 5))

    def test_known_parallel_edges(self):
        lines = np.array([[185, 75, 45, 75], [50, 85, 180, 85]], "f")
        with patch("normal_parts.site_strip.segments", return_value=lines):
            f, p = pairs(self.im, self.box)
        np.testing.assert_allclose(f[0, :3], [130, 10, 40])
        np.testing.assert_allclose(p[0], [185, 80, 45, 80, 10])

    def test_brightness_extension_follows_material(self):
        self.im[75:86, 40:186] = 180
        core, full = [outline(self.im, self.row, flag) for flag in (False, True)]
        self.assertTrue(full[80, 41] and full[80, 184])
        self.assertFalse(core[80, 41] or full[80, 190])
        self.assertGreater(full.sum(), core.sum())

    def test_higher_bar_for_replacing_a_warning(self):
        args = (np.array([[65, 6, 130, 3, 1, 1]]), self.row[None])
        self.assertTrue(self.check.review(self.im, self.prior, *args)[0].any())
        self.prior[5, 5] = True
        self.assertIs(self.check.review(self.im, self.prior, *args)[0], self.prior)

    def test_short_edges_and_large_warnings_are_protected(self):
        self.check.review(
            self.im, self.prior, np.array([[45, 6, 130, 3, 1, 1]]), self.row[None]
        )
        self.check.options(self.im, ~self.prior)
        self.model.assert_not_called()

    def test_repeatable_synthetic_edit_keeps_original(self):
        a, b = [synth(self.im, self.box, np.random.default_rng(42)) for _ in range(2)]
        np.testing.assert_array_equal(a, b)
        self.assertTrue((self.im == 40).all())

    def test_missing_inventory_or_validation_pairs(self):
        self.assertIsNone(Strip.learn(None, [self.im], [self.im], 42))
        empty = np.empty((0, 6))
        self.assertIsNone(Strip.fit(self.box, 20, empty, empty, empty, 42))
