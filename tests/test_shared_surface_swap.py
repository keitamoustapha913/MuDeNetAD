import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.shared_surface_swap import (
    Inspector,
    Swap,
    calibrate,
    exchange,
    fields,
    outline,
    response,
    train,
    triggers,
    update,
)


class SurfaceSwapTest(unittest.TestCase):
    def test_patch_reproducibility_and_inputs_unchanged(self):
        image = np.full((80, 80, 3), 120, "B")
        donor = np.full_like(image, 50)
        a = exchange(image, donor, np.random.default_rng(42))
        b = exchange(image, donor, np.random.default_rng(42))
        for left, right in zip(a, b, strict=True):
            np.testing.assert_array_equal(left, right)
        self.assertTrue(a[1].any())
        self.assertFalse(a[1].all())
        self.assertTrue((image == 120).all())
        self.assertTrue((donor == 50).all())

    def test_limits_exclude_healthy_examples_and_bound_scale(self):
        fields0 = np.stack([np.ones((40, 40), "f") * i for i in [1, 1.1, 1.2]])
        ref = calibrate(fields0)
        self.assertGreaterEqual(ref[1].min(), 0.5)
        limits = {}
        for z in fields0:
            update(limits, fields(z, ref))
        for z in fields0:
            self.assertFalse(any(m.any() for m in triggers(z, ref, limits).values()))

    def test_agreement_must_be_at_same_location(self):
        z = np.zeros((40, 40), "f")
        z[:, :20] = 4
        avg = z.copy()
        avg[:, 20:] = -5
        ref = (avg, np.ones_like(z))
        result = triggers(z, ref, dict.fromkeys(fields(z, ref), 3.5))
        self.assertTrue(result["wide"].any())
        self.assertTrue(result["scaled"].any())
        self.assertFalse(result["agree"].any())

    def test_outline_contains_only_connected_positive_evidence(self):
        z = np.full((40, 40), -1, "f")
        z[5:12, 5:12] = z[25:32, 25:32] = 2
        trigger = np.zeros_like(z, bool)
        self.assertIsNone(outline(z, trigger, 80))
        trigger[0, 0] = True
        self.assertIsNone(outline(z, trigger, 80))
        trigger[8, 8] = True
        mask = outline(z, trigger, 80)
        self.assertTrue(mask[16, 16])
        self.assertFalse(mask[56, 56])
        self.assertFalse(mask[0, 0])

    def test_preserve_nonempty_and_ineligible(self):
        prior = np.eye(10, dtype=bool)
        model = Swap([], None, {}, {})
        for mask in model.options(None, prior).values():
            np.testing.assert_array_equal(mask, prior)
        with patch("normal_parts.shared_surface_swap.previous.Inspector") as base:
            base.predict.return_value = prior
            self.assertIs(Inspector(base, None).predict(None), prior)
            self.assertIs(Inspector(base, model).predict(None), prior)

    def test_seed_repeats_and_network_is_in_eval_mode(self):
        im = np.random.default_rng(7).integers(256, size=(80, 80, 3), dtype="B")
        with torch.random.fork_rng(devices=[]):
            before = torch.get_rng_state()
            runs = [train([im], [im], 42, steps=2) for _ in range(2)]
            self.assertFalse(runs[0].training)
            torch.testing.assert_close(before, torch.get_rng_state())
            a, b = [response(net, [(0, 0, 80, im)]) for net in runs]
            np.testing.assert_array_equal(a, b)
