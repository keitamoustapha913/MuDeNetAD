import unittest

import numpy as np

from normal_parts.site_anchor import alarms, component, decisions, match, render


class AnchorTest(unittest.TestCase):
    def test_move_context_independently(self):
        im = np.zeros((80, 80), "f")
        t = np.zeros((40, 40), "f")
        t[2:5, 3:9] = 1
        t[17:25, 17:25] = 2
        a = np.zeros_like(t, bool)
        a[12:30, 12:30] = True
        im[11:51, 13:53] = t * (~a)
        im[15:55, 17:57] += t * a
        self.assertEqual(match(im, t, ~a)[:2], (11, 13))
        self.assertEqual(match(im, t, a)[:2], (15, 17))

    def test_validation_controls_replacement(self):
        a = np.array(
            [
                [0.4, 0.8, 1, 1, 1],
                [0.8, 0.9, 1, 0, 0],
                [0.4, 0.8, 7, 0, 0],
                [0.6, 0.8, 7, 0, 0],
                [0.7, 0.9, 7, 1, 0],
            ]
        )
        np.testing.assert_array_equal(decisions(a, 2, [True] * 3), [False, True, False])
        np.testing.assert_array_equal(decisions(a, 2, [False] * 3), [True, True, False])
        a[0, 3] = 0
        self.assertFalse(alarms(a, 2).any())

    def test_missing_uses_expected_site(self):
        mask = np.zeros((120, 120), bool)
        mask[54:66, 54:66] = 1
        model = ((72, 72), None, None, [(None, mask, None)])
        positions = ((32, 32), (32, 52))
        missing = render(model, [1, 0.1, 20, 0, 0], positions, 0.5, "union")
        moved = render(model, [1, 0.9, 20, 0, 0], positions, 0.5, "union")
        self.assertTrue(missing[144, 144])
        self.assertFalse(missing[144, 164])
        self.assertTrue(moved[144, 164])

    def test_empty_template(self):
        self.assertIsNone(component(np.zeros((72, 72), "f")))
