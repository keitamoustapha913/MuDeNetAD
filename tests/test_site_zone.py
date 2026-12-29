import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.site_zone import (
    Zone,
    shared_region,
    strongest_warning,
    zone_inputs,
    zone_train,
)


class ZoneTests(unittest.TestCase):
    def setUp(self):
        self.fs = np.zeros((4, 32, 32), "f")
        self.fs[:, 12:20, 12:20] = 5
        self.fs[2, 12:20, 12:20] = 10
        self.t = [{3: 8} for _ in self.fs]

    def test_trust_is_required_to_trigger(self):
        self.assertIsNone(strongest_warning(self.fs, [True, True, False, True], self.t))
        peak = strongest_warning(self.fs, [True] * 4, self.t)
        self.assertAlmostEqual(peak[0], 1.25)
        self.assertEqual(peak[1], 3)
        with self.assertRaises(ValueError):
            strongest_warning(self.fs, [True], self.t)

    def test_agreement_at_shared_location(self):
        peak = strongest_warning(self.fs, [True] * 4, self.t)
        m = shared_region(self.fs, np.array([80, 80]), 64, (160, 160), peak)
        self.assertTrue(m[80, 80])
        self.fs[0] = 0
        self.assertFalse(
            shared_region(self.fs, np.array([80, 80]), 64, (160, 160), peak).any()
        )

    def test_removing_only_trigger(self):
        gate = SimpleNamespace(accept=lambda p: np.array([True]))
        net = Zone(
            SimpleNamespace(radius=64),
            [None] * 4,
            [gate] * 5,
            self.t + [{3: 8}],
            {},
            {},
        )
        result = net.predict(
            np.array([[80, 80, 2], [0, 0, 0]]), self.fs[:, None], (160, 160)
        )
        self.assertEqual(result.keys(), {"intersection", "omit0", "omit1", "omit3"})
        m = result["intersection"]
        np.testing.assert_array_equal(
            m,
            net.predict(
                np.array([[80, 80, 2], [0, 0, 0]]),
                self.fs[:, None],
                (160, 160),
                controls=False,
            ),
        )
        self.assertIs(net.refine(None, m), m)

    def test_flat_inputs(self):
        self.fs.fill(0)
        x = zone_inputs(self.fs, 15, 15)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(x.shape, (32, 32, 7))
        self.assertIsNone(zone_train(self.fs[:, None], np.zeros((1, 32, 32)), 42))

    def test_inventory_requires_landmarks_and_calibration(self):
        for model, train, val in [
            (None, [1], [1]),
            (object(), [], [1]),
            (object(), [1], []),
        ]:
            self.assertIsNone(Zone.from_crowd(model, train, val))

    def test_inventory_reuses_selected_detector(self):
        from unittest.mock import patch

        model = object()
        train, val = [1], [2]
        with (
            patch("normal_parts.site_zone.Surround.fit") as surround,
            patch.object(Zone, "fit") as fit,
        ):
            self.assertIs(Zone.from_crowd(model, train, val), fit.return_value)
            self.assertEqual(surround.call_count, 2)
            for call in surround.call_args_list:
                self.assertEqual(call.args, (model, train, val))
            fit.assert_called_once_with(
                [surround.return_value] * 2, train, val, controls=False
            )
