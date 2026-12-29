import unittest

import numpy as np

from normal_parts import site_cell_reconstruction as recon


class ReconstructionTest(unittest.TestCase):
    def setUp(self):
        self.body = np.zeros((121, 121), "f")
        self.body[55:66, 42:79] = 1
        self.body[50:71, 39:46] = 1
        self.body[47:74, 75:82] = 1
        self.context = np.zeros_like(self.body)
        self.context[59:62, 82:113] = 1
        self.normal = self.body.astype("B")
        self.broken = self.normal.copy()
        self.broken[:, 65:] = 0

    def review(self, test, val=None, home=None, protected=()):
        def images(mask):
            return np.repeat((mask * 255)[None, :, :, None], 3, axis=3)

        table = np.zeros(512, bool)
        table[-1] = True
        if home is None:
            home = np.ones_like(test)
        return recon.review(
            (None, images(self.normal if val is None else val), images(test)),
            table,
            self.body.sum(),
            (2, [(self.body, self.context)]),
            home[None],
            protected,
        )

    def test_learned_end_and_extension_rotate_together(self):
        for turns in range(4):
            result = self.review(np.rot90(self.broken, turns))
            mask = np.rot90(result[0], -turns)
            self.assertTrue(mask[60, 78])
            self.assertTrue(mask[60, 100])
            self.assertFalse(mask[60, 43])

    def test_normal_and_validation_occlusions_are_ignored(self):
        self.assertEqual(self.review(self.normal), {})
        self.assertEqual(self.review(self.broken, self.broken), {})

    def test_rejects_reconstruction_outside_own_cell(self):
        home = np.ones_like(self.normal)
        home[:, 65:] = 0
        self.assertEqual(self.review(self.broken, home=home), {})

    def test_uniform_width_has_no_distinct_ends(self):
        self.assertIsNone(recon.profile(np.ones_like(self.body)))

    def test_prior_color_alarm_is_preserved(self):
        self.assertIn(0, self.review(self.broken))
        self.assertEqual(self.review(self.broken, protected={0}), {})

    def test_ambiguous_pair_is_ignored(self):
        self.assertEqual(self.review(np.hstack([self.broken, self.broken])), {})

    def test_missing_smaller_end_does_not_duplicate_extension(self):
        partial = self.normal.copy()
        partial[:, :55] = 0
        mask = self.review(partial)[0]
        self.assertTrue(mask[60, 42])
        self.assertFalse(mask[60, 100])
