import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.live_scene import Scene
from normal_parts.scene_lighting import Lighting, estimate, perturb, weights


class LightingTests(unittest.TestCase):
    def setUp(self):
        self.im = np.full((48, 96, 3), 100, "B")
        self.uniform = np.ones(576, "f") / 576
        self.model = Lighting(np.full(576, 100, "f"), self.uniform, 0.1)

    def test_require_global_evidence(self):
        changed = self.im.copy()
        changed[:36] = 130
        changed[24:, 48:] = 100
        self.assertIs(self.model(changed), changed)
        whole = perturb(self.im, 1.3)
        np.testing.assert_equal(self.model(whole), self.im)

    def test_dark_saturated_and_ordinary_inputs(self):
        for gain in [0, 0.5, 1.05, 1.6]:
            image = perturb(self.im, gain)
            self.assertIs(self.model(image), image)
        np.testing.assert_equal(self.model(perturb(self.im, 0.75)), self.im)

    def test_weighted_median_tracks_stable_minority(self):
        image = self.im.copy()
        image[12:] = 135
        w = self.uniform.copy()
        w[:144] *= 8
        self.assertAlmostEqual(estimate(image, self.model.reference, w / w.sum()), 1.0)
        self.assertAlmostEqual(
            estimate(image, self.model.reference, self.uniform), 1.35, places=5
        )

    def test_fit_reproducible_without_advancing_torch_rng(self):
        torch.set_num_threads(1)
        data = np.stack([self.im] * 8)
        data[::2, :, :48] = 200
        state = torch.get_rng_state()
        ref, w = weights(data, 7)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        other = Lighting.fit(data, [self.im], 7)
        np.testing.assert_equal(other.weight, w)
        np.testing.assert_equal(other.reference, ref)
        self.assertGreater(w.reshape(24, 24)[:, 12:].sum(), 0.5)
        self.assertIs(other(self.im), self.im)

    def test_all_scene_stages_receive_the_same_corrected_image(self):
        inventory = Mock()
        mask = np.zeros(self.im.shape[:2], bool)
        inventory.predict.return_value = mask
        scene = Scene(
            inventory,
            Mock(return_value=mask),
            None,
            composition=Mock(),
            lighting=self.model,
        )
        scene.predict(perturb(self.im, 1.3))
        corrected = inventory.predict.call_args.args[0]
        np.testing.assert_equal(corrected, self.im)
        self.assertIs(scene.shortage.call_args.args[0], corrected)
        self.assertIs(scene.composition.predict.call_args.args[0], corrected)

    def test_select_accounts_for_normal_shift_between_splits(self):
        from unittest.mock import patch

        train = [self.im] * 8
        valid = [perturb(self.im, 1.04)] * 8
        with patch(
            "normal_parts.scene_lighting.weights",
            return_value=(self.model.reference, self.uniform),
        ):
            selected, controls, index = Lighting.select(train, valid, 42)
        self.assertEqual(index, 0)
        self.assertAlmostEqual(controls[0].limit, 0.08, places=5)
        self.assertAlmostEqual(selected.limit, 0.12, places=5)
        shifted = perturb(self.im, 1.10)
        self.assertIs(selected(shifted), shifted)
        self.assertIsNot(controls[0](shifted), shifted)
        np.testing.assert_equal(selected(perturb(self.im, 0.75)), self.im)

    def test_choose_uniform_when_learned_weight_tracks_unstable_region(self):
        from unittest.mock import patch

        train = [self.im.copy() for _ in range(8)]
        train[0][:2, :4] = 180
        w = np.zeros(576, "f")
        w[0] = 1
        with patch(
            "normal_parts.scene_lighting.weights",
            return_value=(self.model.reference, w),
        ):
            selected, _, idx = Lighting.select(train, [self.im] * 24, 7)
        self.assertEqual(idx, 1)
        np.testing.assert_allclose(selected.weight, self.uniform)

    def test_no_selection_without_validation(self):
        with self.assertRaises(ValueError):
            Lighting.select([self.im], [], 7)

    def test_unknown_lighting_mode_rejected_before_training(self):
        from normal_parts.live_scene import fit_scenes

        with self.assertRaises(ValueError):
            fit_scenes([], 42, lighting="misspelled")
