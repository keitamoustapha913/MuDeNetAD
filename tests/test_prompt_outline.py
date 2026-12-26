from unittest import TestCase

import numpy as np
import torch

from normal_parts.outline_extension import segment
from normal_parts.prompt_outline import example, learn
from normal_parts.prompt_results import accept, replay
from normal_parts.warning_cache import pack, unpack


class PromptTests(TestCase):
    def test_roundtrip_non_aligned(self):
        m = np.eye(13, dtype=bool)
        np.testing.assert_array_equal(m, unpack(pack(m), m.shape))
        with self.assertRaises(ValueError):
            unpack(pack(m)[:-1], m.shape)

    def test_augmentation_and_fit(self):
        tile = np.zeros((112, 112, 4), np.uint8)
        tile[45:65, 45:65] = 255
        data, target = example(tile, np.random.default_rng(42))
        self.assertEqual(data.shape, (80, 80, 4))
        self.assertEqual(target.shape, (80, 80))
        self.assertTrue(target.any())
        self.assertFalse(np.array_equal(target > 0.5, data[:, :, 3] > 0))
        with torch.random.fork_rng(devices=[]):
            net = learn([tile], 42, steps=1)
        p = segment(net, tile[:, :, :3], tile[:, :, 3] > 0)
        self.assertEqual(p.shape, tile.shape[:2])
        self.assertTrue(np.isfinite(p).all())

    def test_rejects_empty_large_and_disconnected_prompts(self):
        x = np.zeros((100, 100, 3), np.uint8)
        for mask in (
            np.zeros((100, 100), bool),
            np.ones((100, 100), bool),
            np.eye(100, dtype=bool),
        ):
            self.assertIsNone(segment(None, x, mask))

    def test_decision_is_independent_of_ground_truth(self):
        self.assertTrue(accept(20, 35, 15, "grow"))
        self.assertFalse(accept(20, 35, 15, "trim"))
        self.assertFalse(accept(20, 35, 0, "both"))
        for hit in (0, 15):
            rows = {
                "photo": {s: {"0.5": [hit, 35, 15]} for s in ("42", "7", "13", "31")}
            }
            self.assertEqual(
                replay({"photo": [40, 5, 20]}, rows, "42", "0.5", "grow")["photo"],
                [40, hit, 35],
            )
        with self.assertRaises(ValueError):
            replay({"photo": [40, 0, 10]}, rows, "42", "0.5", "grow")


class ExtensionTests(TestCase):
    def test_only_connected_support_can_grow(self):
        from normal_parts.outline_extension import expand

        mask = np.zeros((4, 10), bool)
        mask[2, 0] = True
        fine = np.zeros_like(mask)
        fine[2, :3] = True
        fine[2, 8:] = True
        wider = np.zeros_like(mask)
        wider[2, 2:] = True
        probability = np.ones(mask.shape)
        probability[2, 5] = 0.75
        result = expand(mask, {"0_1_0.25": fine, "1_1_0.25": wider}, probability, 0.75)
        self.assertEqual(int(result.sum()), 5)
        self.assertTrue(result[2, :5].all())
        self.assertEqual(int(mask.sum()), 1)

    def test_no_extension_for_empty_mask_or_other_route(self):
        from unittest.mock import Mock

        from normal_parts.outline_extension import ExtendedInspector, OutlineExtension

        color = Mock()
        empty = np.zeros((4, 10), bool)
        self.assertIs(OutlineExtension(color, None).refine(None, empty), empty)
        color.masks.assert_not_called()
        self.assertIsNone(OutlineExtension.fit(None, None, 42))
        prior = Mock()
        self.assertIs(
            ExtendedInspector(prior, None).predict(None), prior.predict.return_value
        )

    def test_color_control_must_contain_neural_growth(self):
        from normal_parts.prompt_color_results import replay as color_replay

        rows = {s: [5, 4, 5] for s in ("42", "7", "13", "31", "color")}
        rows["42"] = [5, 4, 7]
        with self.assertRaises(ValueError):
            color_replay({"k": [5, 1, 1]}, {"k": {"0": rows}}, "0", "42")
