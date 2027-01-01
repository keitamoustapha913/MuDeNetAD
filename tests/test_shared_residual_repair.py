import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts import shared_residual_repair as repair
from normal_parts.shared_residual_repair_report import differences


class RepairTests(unittest.TestCase):
    def test_direction_channels_rotate_twice_as_fast(self):
        im = np.zeros((110, 160, 3), np.uint8)
        im[:, 80:] = 255
        row = np.zeros_like(im)
        row[55:] = 255
        a, b = repair.encode(im), repair.encode(row)
        self.assertAlmostEqual(a[2, 54, 79], -b[2, 54, 79])
        self.assertGreater(a[2, 54, 79], 0)
        self.assertTrue(np.isfinite(a).all())

    def test_deterministic_training_leaves_rng_alone(self):
        x = torch.rand(3, 4, 36, 40)
        c = np.array([[[18.0, 20.0]]] * 3)
        state = torch.get_rng_state()
        a = repair.fit(x, c, 42, steps=2)
        b = repair.fit(x, c, 42, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(torch.equal(a(x), b(x)))
        _, pos = repair.proposals(x, c, a)
        self.assertTrue((np.linalg.norm(pos - c, axis=-1) >= 0.72 * 14).all())

    def test_disconnected_color_regions_have_separate_evidence(self):
        image = np.zeros((32, 32, 3), np.uint8)
        table = repair.palette([image])
        image[3:9, 3:9] = [64, 0, 0]
        image[22:25, 22:25] = [64, 0, 0]
        labels, mass = repair.regions(image, table)
        self.assertEqual(len(mass), 3)
        self.assertEqual(mass[0], 0.0)
        self.assertGreater(mass[labels[5, 5]], mass[labels[23, 23]])
        self.assertEqual(repair.regions(image, repair.palette([image]))[1].max(), 0)

    def test_held_out_color_not_used_in_reference(self):
        good = np.zeros((24, 24, 3), np.uint8)
        valid = good.copy()
        valid[10:15, 10:15] = [80, 0, 0]
        table, cutoff = repair.calibrate([good, good, valid], 2)
        self.assertEqual(table[20, 0, 0], 20)
        self.assertGreater(cutoff, 0)
        self.assertEqual(repair.regions(valid, table)[1].max(), cutoff)

    def test_preserve_other_shortages_and_enforce_spatial_bounds(self):
        r = repair.Repair.__new__(repair.Repair)
        r.rest = Mock()
        im = np.zeros((40, 60, 3), np.uint8)
        broad = np.ones(im.shape[:2], bool)
        local = np.eye(*im.shape[:2], dtype=bool)
        r.minimum = 1
        r.table = repair.palette([im])
        r.cutoff = 0
        r.lower = np.array([20.0, 20.0])
        r.upper = np.array([80.0, 80.0])
        r.ref = None
        r.models = {"partial": (None, 1)}
        points = np.array([[20, 30], [25, 65]])
        r.rest.options.return_value = {"complete": broad}
        with (
            patch.object(repair, "proposals") as scan,
            patch.object(repair, "localize", return_value=local) as locate,
        ):
            self.assertIs(r.options(im, points, 0, broad, broad)["complete"], broad)
            scan.assert_not_called()
            r.rest.options.return_value = {"complete": ~broad}
            scan.return_value = (
                torch.tensor([[3.0, 2.0]]),
                np.array([[[10.0, 10.0], [30.0, 40.0]]]),
            )
            result = r.options(im, points, 0, broad, broad)
            np.testing.assert_array_equal(locate.call_args.args[1], [30, 40])
            np.testing.assert_array_equal(result["complete"], local)
            self.assertIs(result["baseline"], broad)
            self.assertIs(r.options(im, points, 1, broad, broad)["complete"], broad)

    def test_audit_reports_prediction_size_and_intersection(self):
        a = [("good", 0, 0, 0), ("structural_anomalies", 20, 20, 400)]
        b = [a[0], ("structural_anomalies", 20, 17, 24)]
        self.assertEqual(
            list(differences(a, b)), ["structural_anomalies 0 20 20 400 17 24"]
        )
        with self.assertRaises(ValueError):
            list(differences(a, b[::-1]))


class OcclusionTests(unittest.TestCase):
    def test_partial_cover_rotates_and_keeps_source(self):
        from normal_parts.shared_residual_occlusion import cover

        image = np.arange(110 * 160, dtype="uint8").reshape(110, 160, 1).repeat(3, 2)
        original = image.copy()
        center = np.array([49.5, 59.5])
        for turn in range(4):
            altered = cover(image, center, 0.5, turn)
            box = np.rot90(altered[43:57, 53:67], turn)
            self.assertEqual(len(np.unique(box[:7])), 1)
            np.testing.assert_array_equal(
                box[7:], np.rot90(original[43:57, 53:67], turn)[7:]
            )
        np.testing.assert_array_equal(image, original)

    def test_suppress_only_the_other_centers(self):
        from normal_parts.shared_residual_occlusion import cases

        im = np.zeros((110, 160, 3), np.uint8)
        points = np.array([[20.0, 20.0], [30.0, 60.0], [50.0, 50.0]])
        examples = list(cases([im], [points], 0.5))
        self.assertEqual(len(examples), 3)
        for i, (_, remaining, target) in enumerate(examples):
            np.testing.assert_array_equal(target, points[i])
            np.testing.assert_array_equal(remaining, np.delete(points, i, axis=0))
