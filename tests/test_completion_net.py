import unittest
from unittest.mock import Mock

import numpy as np
import torch

from completion_net import features, proposals, simulate, train


class CompletionTests(unittest.TestCase):
    def test_synthetic_labels_and_reproducibility(self):
        patches = np.zeros((4, 40, 40, 3), "B")
        rng = np.random.default_rng(42)
        for _ in range(60):
            image, prior, target = simulate(patches[0], rng)
            self.assertTrue(prior.any())
            self.assertFalse((prior & ~target).any())
            self.assertTrue(np.isfinite(features(image, prior)).all())
        before = torch.random.get_rng_state()
        fits = [train(patches, 7, steps=2) for _ in range(2)]
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        for a, b in zip(*(net.parameters() for net in fits)):
            self.assertTrue(torch.equal(a, b))

    def test_no_new_alert_and_no_distant_growth(self):
        image = np.zeros((80, 80, 3), "B")
        mask = np.zeros(image.shape[:2], bool)
        net = Mock()
        self.assertTrue(all(m is mask for m in proposals(net, image, mask).values()))
        mask[0, 0] = mask[-1, -1] = True
        self.assertTrue(all(m is mask for m in proposals(net, image, mask).values()))
        net.assert_not_called()

    def test_only_connected_additions_survive(self):
        image = np.zeros((80, 80, 3), "B")
        mask = np.zeros(image.shape[:2], bool)
        mask[34:46, 34:46] = True
        logits = torch.full((1, 1, 40, 40), -10.0)
        logits[:, :, 2:4, 2:4] = 10
        logits[:, :, 14:26, 20:29] = 1
        output = proposals(Mock(return_value=logits), image, mask)
        self.assertTrue(all((m[mask]).all() for m in output.values()))
        self.assertFalse(output["half"][21:24, 21:24].any())
        self.assertGreater(output["half"].sum(), mask.sum())
        np.testing.assert_array_equal(output["strict"], mask)

    def test_audit_forbids_deleting_pixels_or_triggering_new_warnings(self):
        from completion_audit import compare

        lines = [
            "p good/0 0 0 0 0 0",
            "p structural_anomalies/a 4 2 2 2 2",
            "p logical_anomalies/b 8 8 8 8 8",
        ]
        key = "structural_anomalies/a"
        choices = {m: [4, 3, 3] for m in ["half", "strict", "dilate"]}
        data = ["p", 42, {key: choices}]
        result = compare(data, lines)
        self.assertEqual(result["half"][1], {"structural_anomalies": [0, 1]})
        choices["half"] = [4, 3, 2]
        with self.assertRaisesRegex(ValueError, "extension"):
            compare(data, lines)
        with self.assertRaisesRegex(ValueError, "replacement"):
            compare(["p", 42, {"good/0": choices}], lines)

    def test_blind_control_removes_only_appearance(self):
        from completion_net import MaskOnly

        x = torch.arange(80).reshape(1, 4, 4, 5)
        copy = x.clone()
        out = MaskOnly()(x)
        self.assertTrue(torch.equal(x, copy))
        self.assertFalse(out[:, :3].any())
        self.assertTrue(torch.equal(out[:, 3], x[:, 3]))

    def test_paired_examples_preserve_positive_draws(self):
        from completion_net import training_batch

        patches = np.full((4, 40, 40, 3), 120, "B")
        a, b = (np.random.default_rng(42) for _ in range(2))
        plain = training_batch(patches, a, False)
        paired = training_batch(patches, b, True)
        self.assertEqual(len(paired), 2 * len(plain))
        for i, original in enumerate(plain):
            for x, y in zip(original, paired[i]):
                np.testing.assert_array_equal(x, y)
            image, mask, target = paired[i + len(plain)]
            np.testing.assert_array_equal(image, patches[0])
            np.testing.assert_array_equal(mask, original[1])
            np.testing.assert_array_equal(mask, target)
        self.assertEqual(a.random(), b.random())
