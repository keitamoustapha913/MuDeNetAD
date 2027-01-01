import unittest

import numpy as np
import torch

from normal_parts import shared_part_mix as mix


def sample_groups():
    rng = np.random.default_rng(42)
    a = np.zeros((24, 24), "f")
    a[6:18, 6:18] = 160
    b = 160 - a
    return (
        np.stack(
            [
                rng.permutation([a, b, a, b]) + rng.normal(0, 3, (4, 24, 24))
                for _ in range(60)
            ]
        )
        .clip(0, 255)
        .astype("B")
    )


class MixTests(unittest.TestCase):
    def test_learn_inventory_and_substitution(self):
        x = sample_groups()
        state = torch.get_rng_state()
        model = mix.Mix.learn(x[:48], x[48:], 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(model.reliable(48, 12))
        self.assertEqual(sorted(model.expected.tolist()), [0, 0, 2, 2])
        p = model.net(mix.encode(x[48:]))
        self.assertTrue((mix.frequencies(p) == model.expected).all())
        p[0] = p[0, :1].repeat(4, 1)
        self.assertFalse(torch.equal(mix.frequencies(p)[0], model.expected))
        self.assertFalse(
            mix.Mix.learn(x[:48], x[48:], 42, shuffle=True).reliable(48, 12)
        )

    def test_quarter_turn_and_brightness(self):
        x = sample_groups()[:2].astype("f")
        torch.testing.assert_close(
            mix.encode(x),
            mix.encode(np.rot90(x, axes=(-2, -1)) + 13),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_find_enclosure_and_ignore_disconnected_clutter(self):
        x = torch.zeros(3, 1, 96, 128)
        x[:, :, 10:80, 10:80] = 0.5
        x[:, :, 10:80, 95:125] = 0.8
        m = mix.support(x, torch.tensor([[[30, 30], [50, 60]]]))
        self.assertTrue(m[35, 45])
        self.assertFalse(m[35, 105])
        self.assertIsNone(mix.support(x * 0, torch.tensor([[[30, 30]]])))

    def test_only_overrepresented_group_is_projected(self):
        m = mix.Mix(None, torch.tensor([1, 1]), 0, (1, 1), [np.ones((24, 24), "B")] * 2)
        mask = m.surplus(
            (96, 128),
            torch.tensor([1, 0, 1]),
            torch.tensor([[20, 20], [45, 45], [70, 70]]),
            9,
        )
        self.assertTrue(mask[20, 20] and mask[70, 70])
        self.assertFalse(mask[45, 45])

    def test_reject_collapse_and_unstable_validation(self):
        for counts, agreement in [
            ([4, 0], (10, 10)),
            ([2, 2], (10, 8)),
            ([2, 2], (9, 10)),
        ]:
            self.assertFalse(
                mix.Mix(None, torch.tensor(counts), 0, agreement, []).reliable(10, 10)
            )

    def test_confidence_controls_balanced_total_warning(self):
        image = np.zeros((96, 128, 3), "B")
        area = np.zeros((96, 128), "B")
        area[8:80, 8:84] = 1
        points = torch.tensor([[20, 20], [40, 40], [60, 60]])
        scores = torch.tensor([8.0, 7.0, 2.0])
        pred = torch.tensor([[[0.95, 0.05], [0.8, 0.2]]])
        model = mix.Mix(lambda _: pred, torch.tensor([1, 1]), 0.9, (1, 1), [])
        args = (image, scores, points, 9, scores[None], points[None])
        low = model.options(*args, area)
        self.assertTrue(low["unguarded"].any())
        self.assertFalse(low["complete"].any())
        model.confidence = 0.75
        high = model.options(*args, area)
        np.testing.assert_array_equal(high["complete"], area.astype(bool))
        fallback = model.options(*args, None)
        self.assertTrue(fallback["complete"].any())
        np.testing.assert_array_equal(fallback["complete"], high["identity"])
