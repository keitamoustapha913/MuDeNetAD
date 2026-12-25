import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.mobile_finish import MobileFinish, corrupt, train
from normal_parts.mobile_surface import MobileSurface


class TestMobileFinish(unittest.TestCase):
    def setUp(self):
        self.im = np.full((96, 96, 3), 127, "uint8")
        self.mask = np.zeros((96, 96), "uint8")
        self.mask[24:72, 30:66] = 1

    def test_corruption_uses_only_proposed_support_for_labels(self):
        tile = np.dstack([self.im, self.mask])
        for mode in range(1, 5):
            out, label = corrupt(tile, np.random.default_rng(42), mode)
            self.assertTrue(label.any())
            self.assertFalse(label[self.mask == 0].any())
            self.assertTrue(np.any(out != self.im))
        np.testing.assert_array_equal(tile[:, :, :3], self.im)
        for mode, mask in [(0, self.mask), (1, self.mask * 0)]:
            out, label = corrupt(
                np.dstack([self.im, mask]), np.random.default_rng(1), mode
            )
            np.testing.assert_array_equal(out, self.im)
            self.assertFalse(label.any())

    def test_calibration_excludes_border_and_selects_one_region(self):
        values = np.zeros((48, 48), "f")
        values[:10, :10] = 100
        values[14:24, 16:30] = 2
        values[26:34, 16:30] = 1
        with patch("normal_parts.mobile_finish.train") as fit:
            fit.return_value.raw.return_value = values
            model = MobileFinish.learn(
                self.im[None], self.mask[None], self.mask > 0, [self.im], 42
            )
            self.assertEqual(model.limit, 2)
            self.assertIsNone(model.refine(self.im))
            values[14:24, 16:30] = 3
            patch_mask = model.refine(self.im)
            self.assertTrue(patch_mask[40, 40])
            self.assertFalse(patch_mask[58, 40])
            self.assertFalse(patch_mask[:20].any())
            values.fill(-1)
            self.assertFalse(model.score(self.im)[1].any())

    def test_no_proposals_skip_training(self):
        self.assertIsNone(
            MobileFinish.learn(
                self.im[None], self.mask[None] * 0, self.mask > 0, [self.im], 1
            )
        )

    def test_one_step_is_reproducible(self):
        def run():
            model = train(self.im[None], self.mask[None], 7, steps=1)
            return model.raw(self.im)

        np.testing.assert_array_equal(run(), run())

    def test_specific_alert_requires_stronger_surface_evidence(self):
        model = MobileSurface()
        model.finish = Mock()
        model.local_finish_limit = 3.0
        model.damage = Mock(return_value=(self.mask, "local_damage"))
        for score in [2.5, 3.0]:
            model.finish.score.return_value = score, self.mask == 0
            self.assertEqual(model.predict(self.im, "none")[1], "local_damage")
        model.finish.score.return_value = 4, self.mask == 0
        self.assertEqual(model.predict(self.im, "none")[1], "changed_finish")
        self.assertEqual(
            model.predict(self.im, "none", neural=False)[1], "local_damage"
        )
        self.assertEqual(model.predict(self.im, "missing")[1], "local_damage")
        model.damage.return_value = None
        self.assertIsNone(model.predict(self.im, "none"))

    def test_only_refine_existing_generic_alerts(self):
        model = MobileSurface()
        model.finish = Mock()
        model.finish.refine.return_value = self.mask > 0
        model.damage = Mock()
        for result in [
            None,
            (self.mask, "unusual_color"),
            (self.mask, "filled_center"),
            (self.mask, "boundary"),
        ]:
            model.damage.return_value = result
            self.assertIs(model.predict(self.im, "none"), result)
        for event in ["missing", "extra", "type_shortage", "missing_other"]:
            model.damage.return_value = (self.mask, "scene_damage")
            self.assertIs(model.predict(self.im, event), model.damage.return_value)
        model.predict(self.im, "none", neural=False)
        model.finish.refine.assert_not_called()
        for name in ["scene_damage", "unexplained_detail"]:
            model.damage.return_value = (self.mask, name)
            self.assertEqual(model.predict(self.im, "none")[1], name)
            model.damage.return_value = (self.mask == 0, name)
            self.assertEqual(model.predict(self.im, "none")[1], "changed_finish")
