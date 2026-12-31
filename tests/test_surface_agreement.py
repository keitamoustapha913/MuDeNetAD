import unittest

import numpy as np

from normal_parts.surface_agreement import calibrate, fields, localize, predict, window
from normal_parts.surface_agreement_results import EARLIER, compare


class TestAgreement(unittest.TestCase):
    def setUp(self):
        self.z = np.zeros((80, 80), "f")
        self.fit = calibrate([(self.z, self.z, self.z)] * 3)

    def test_equal_response_abstains(self):
        peaks, options = predict((self.z, self.z, self.z), self.fit)
        self.assertTrue(np.isfinite(peaks).all())
        self.assertEqual(options, [None] * 6)

    def test_one_sided_response_rejected_by_minimum(self):
        a = self.z.copy()
        a[25:50, 25:50] = 4
        _, options = predict((a, self.z, self.z), self.fit)
        self.assertTrue(options[2][0][35, 35])
        self.assertIsNone(options[4])

    def test_shared_location_wins_over_individual_peak(self):
        self.z.fill(-4)
        self.fit = calibrate([(self.z, self.z, np.zeros_like(self.z))])
        a = self.z.copy()
        b = self.z.copy()
        a[5:20, 5:20] = 6
        b[60:75, 60:75] = 6
        a[30:50, 30:50] = b[30:50, 30:50] = 5
        for model in (
            fields((a, b, np.zeros_like(self.z))),
            fields((b, a, np.zeros_like(self.z))),
        ):
            self.assertEqual(model[2].max(), 5)
        response = (a, b, np.zeros_like(self.z))
        self.assertFalse(predict(response, self.fit)[1][0][0].any())
        for tight, wide in predict(response, self.fit, centered=True)[1]:
            self.assertTrue(tight[40, 40])
            self.assertFalse(wide[10, 10])
            self.assertTrue(np.all(tight <= wide))

    def test_live_prediction_restores_coordinates_and_respects_fallback(self):
        mask = np.zeros((160, 160), bool)
        mask[60:100, 60:100] = True
        empty = np.zeros_like(mask)
        ordinary = mask.copy()
        inputs = (self.z, self.z, self.z)
        self.assertIs(localize(inputs, self.fit, mask, empty, ordinary), ordinary)
        a = self.z.copy()
        a[25:50, 25:50] = 4
        inputs = (a, a, self.z)
        self.assertIs(localize(inputs, self.fit, mask, mask, empty), mask)
        result = localize(inputs, self.fit, mask, empty, ordinary)
        self.assertTrue(result[80, 80])
        self.assertFalse(result[35, 35])
        self.assertFalse(np.array_equal(result, ordinary))

    def test_window_does_not_wrap(self):
        self.z[:4, :4] = 1
        self.assertEqual(self.z[window(self.z.astype(bool))].shape, (24, 24))


class TestAudit(unittest.TestCase):
    def setUp(self):
        self.old = [[0, 0]] * (len(EARLIER) + 1)
        self.base = {"k": (10, self.old)}
        self.peaks = [[0] * 3 for _ in range(6)]
        self.peaks[2][0] = 2
        self.pair = [[4, 6], [5, 11]]
        self.record = {
            "limits": [[1] * 3] * 6,
            "images": {
                "k": [10, self.peaks, [None, None, self.pair, None, None, None]]
            },
        }

    def test_relocate_only_confirmed(self):
        self.old[-1] = [0, 2]
        self.assertEqual(
            compare(self.base, self.record)["k"][1][-3:-1], [[0, 2], [0, 2]]
        )
        self.old[1 + EARLIER.index("paired")] = [0, 2]
        self.assertEqual(
            compare(self.base, self.record)["k"][1][-3:-1], [[4, 6], [4, 6]]
        )

    def test_preserve_earlier_detector(self):
        self.old[:] = [[3, 7]] * len(self.old)
        self.assertTrue(
            all(v == [3, 7] for v in compare(self.base, self.record)["k"][1])
        )

    def test_threshold_equality(self):
        self.peaks[2][0] = 1
        with self.assertRaises(ValueError):
            compare(self.base, self.record)

    def test_no_lost_hits_in_wider_outline(self):
        self.pair[1] = [3, 11]
        with self.assertRaises(ValueError):
            compare(self.base, self.record)

    def test_replace_drops_old_pair_when_joint_peak_is_weak(self):
        self.old[-1] = [0, 2]
        self.old[1 + EARLIER.index("plain_texture_tight")] = [1, 3]
        self.assertEqual(compare(self.base, self.record)["k"][1][-1], [4, 6])
        self.record["images"].clear()
        self.assertEqual(compare(self.base, self.record)["k"][1][-1], [1, 3])
