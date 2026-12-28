import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts import site_color_transfer as transfer
from normal_parts.site_cross_section import Section
from normal_parts.site_pallor import Profile


class TransferTest(unittest.TestCase):
    def test_center_encoding_preserves_context_and_source(self):
        x = np.float32([[0.3, 0.75, 0.5], [0.2, 0.75, 1]])
        for mode, expected in zip(
            transfer.MODES,
            ([0.5, 1], [0, 0], [0, 1], [0, 1], [0, 0.25], *([[0.5, 1]] * 4)),
            strict=True,
        ):
            encoded = transfer.encode(x, mode)
            np.testing.assert_array_equal(encoded[:, :2], x[:, :2])
            np.testing.assert_allclose(encoded[:, 2], expected)
        np.testing.assert_allclose(x[:, 2], [0.5, 1])

    def test_shared_residual_weights_are_frozen_across_views(self):
        rng = np.random.default_rng(16)
        images = rng.integers(0, 256, (12, 72, 72, 3), dtype="B")
        data = transfer.samples(images)
        self.assertEqual(data.shape, (3072, 4))
        np.testing.assert_array_equal(data, transfer.samples(images))
        shared = transfer.fit(data, 7, "residual")
        net = shared[1]
        params = [p.detach().clone() for p in net.parameters()]
        x = torch.from_numpy(data[:5, :3])
        torch.testing.assert_close(net(x), x[:, :1] + net.net(x))
        frames = images[:, :16, :16]
        strips = images[:, :, :9]
        with (
            patch("normal_parts.site_pallor.learners", side_effect=AssertionError),
            patch(
                "normal_parts.site_cross_section.train_models",
                side_effect=AssertionError,
            ),
        ):
            profile = Profile.learn(
                np.ones((16, 16), bool), frames[:9], frames[9:], 7, shared=shared
            )
            section = Section.fit(None, strips[:9], strips[9:], 7, shared=shared)
        self.assertIs(profile.net, section.net)
        for old, new in zip(params, net.parameters(), strict=True):
            self.assertTrue(torch.equal(old, new))
        for frame, strip in zip(frames, strips, strict=True):
            self.assertFalse(any(m.any() for m in profile.seeds(frame)))
            limits = section.limits[section.group(strip)]
            self.assertTrue((section.maps(strip).max((1, 2)) <= limits).all())

    def test_alternatives_start_from_same_prior(self):
        empty = np.zeros((4, 4), bool)
        detected = ~empty
        first = Mock()
        first.options.return_value = [empty, detected]
        models = {mode: (None, None) for mode in transfer.OUTPUTS}
        models["full"] = (first, None)
        results = transfer.transferred(models, empty, None)
        self.assertIs(results[0], detected)
        self.assertTrue(all(m is empty for m in results[1:]))
        self.assertTrue(
            all(m is detected for m in transfer.transferred(models, detected, None))
        )
        first.options.assert_called_once()

    def test_only_untracked_collections_train_predictor(self):
        from pathlib import Path

        roots = [Path(f"collection{i}") for i in range(5)]
        views = {(r, 7): (None, None) for r in roots}
        views[roots[0], 7] = (object(), None)
        views[roots[-1], 7] = (None, object())
        with (
            patch("normal_parts.data.load_normals", side_effect=lambda p: p),
            patch.object(transfer, "select", return_value=((None, None), [])),
            patch.object(transfer, "samples", return_value=np.ones((5, 4))) as sample,
            patch.object(transfer, "fit", side_effect=lambda *args: object()) as fit,
            patch("normal_parts.site_pallor.Pallor.learn") as frame,
            patch("normal_parts.site_cross_section.Section.learn") as strip,
        ):
            models = transfer.learn(views, roots, 7)
        self.assertEqual(set(models), {(roots[0], 7), (roots[-1], 7)})
        self.assertEqual(
            [c.args[0] for c in sample.call_args_list],
            [r / "train/good" for r in roots[1:-1]],
        )
        self.assertEqual(fit.call_count, len(transfer.MODES))
        for i in range(len(transfer.MODES)):
            self.assertIs(
                frame.call_args_list[i].kwargs["shared"],
                strip.call_args_list[i + len(transfer.MODES)].kwargs["shared"],
            )
