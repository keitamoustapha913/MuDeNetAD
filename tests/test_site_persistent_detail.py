import unittest

import numpy as np
import torch

from normal_parts import site_persistent_detail as detail


class DetailTests(unittest.TestCase):
    def test_reverse_contrast(self):
        # A bright stripe vanishing into dark surroundings and its negative.
        a = np.array(
            [[40, 3, 100, 5, 8, 2, 45, 40, 50], [-40, 3, 155, 5, 8, 2, 210, 205, 215]],
            "f",
        )
        data = detail.encode(a, "paired")
        np.testing.assert_array_equal(data[0], data[1])
        self.assertEqual(data[0, -2], 55)
        self.assertEqual(data[0, -1], 50)

    def test_components_and_inverse_registration(self):
        mask = np.zeros((20, 30), bool)
        mask[2:4, 3:5] = True
        mask[6:10, 8:11] = True
        mat = np.float32([[1, 0, 3], [0, 1, -1]])
        pred = detail.project(detail.regions(mask), mat, 4)
        self.assertEqual(pred.sum(), 12)
        self.assertTrue(pred[5:9, 11:14].all())
        self.assertFalse(detail.project(detail.regions(mask), mat, 12).any())

    def test_constant_inputs_produce_no_synthetic_training_pairs(self):
        frames = np.full((8, 48, 64, 3), 80, "B")
        ref, train = detail.Reference.learn(frames)
        model = detail.Detail.learn(ref, train, 42)
        self.assertIsNone(model.model)
        detail.calibrate([model], frames)
        prior = np.zeros(frames.shape[1:3], bool)
        self.assertFalse(model.predict(frames[0], prior).any())
        prior[3, 4] = True
        self.assertIs(model.predict(None, prior), prior)

    def test_paired_examples_add_negative_controls(self):
        rng = np.random.default_rng(42)
        x = rng.integers(10, 60, (4, 48, 48), dtype="B")
        x[:, :, 12:17] = 180
        ref = detail.Reference(
            x[0], None, detail.contrast(x[0]), np.ones_like(x[0]), np.ones_like(x[0])
        )
        ordinary = ref.examples(x, 7, "signed")
        paired = ref.examples(x, 7, "paired")
        self.assertGreater(len(paired[0]), len(ordinary[0]))
        self.assertTrue(torch.equal(ordinary[1], paired[1]))
        self.assertGreater(len(paired[1]), 0)
        nets = [detail.fit(paired, 7, steps=3) for _ in range(2)]
        self.assertTrue(torch.equal(nets[0](paired[1]), nets[1](paired[1])))

    def test_growth_requires_contact_and_preserves_core(self):
        mask = np.zeros((20, 30), bool)
        mask[6:10, 8:11] = True
        extra = np.zeros_like(mask)
        extra[7:10, 10:14] = True
        extra[16:19, 20:24] = True
        mat = np.eye(2, 3, dtype="f")
        extension = detail.regions(extra)
        pred = detail.project(detail.regions(mask), mat, 4, extension=extension)
        self.assertTrue(pred[mask].all())
        self.assertTrue(pred[8, 13])
        self.assertFalse(pred[17, 22])
        self.assertFalse(
            detail.project(detail.regions(mask), mat, 12, extension=extension).any()
        )

    def test_padding_and_search_margin_are_excluded(self):
        shape = (80, 100)
        valid = detail.supported(shape, np.float32([[1, 0, 10], [0, 1, -4]]))
        expected = np.zeros(shape, bool)
        expected[19:65, 15:75] = True
        np.testing.assert_array_equal(valid, expected)

    def test_network_outline_needs_a_confident_center(self):
        model = detail.NeuralDetail(None, None, 3.0, 4)
        scores = np.zeros((20, 30), "f")
        scores[4:8, 5:14] = 1.0
        scores[13:16, 6:9] = 1.0
        mat = np.eye(2, 3, dtype="f")
        self.assertFalse(model.outline(scores, mat).any())
        scores[4:6, 5:8] = 4.0
        pred = model.outline(scores, mat)
        self.assertEqual(pred.sum(), 36)
        self.assertTrue(pred[4:8, 5:14].all())
        self.assertIs(model.predict(None, pred), pred)

    def test_no_contrast_disables_neural_detail(self):
        images = np.full((8, 48, 64, 3), 127, "B")
        ref, train = detail.Reference.learn(images)
        model = detail.NeuralDetail.learn(ref, train, 42)
        detail.calibrate_neural([model], images)
        self.assertFalse(model.predict(images[0], np.zeros((48, 64), bool)).any())

    def test_neural_training_learns_from_nonempty_bank(self):
        rng = np.random.default_rng(42)
        x = rng.integers(10, 60, (4, 48, 48), dtype="B")
        x[:, :, 12:17] = 180
        ref = detail.Reference(
            x[0], None, detail.contrast(x[0]), np.ones_like(x[0]), np.ones_like(x[0])
        )
        model = detail.NeuralDetail.learn(ref, x, 42)
        self.assertIsNotNone(model.model)
        self.assertTrue(np.isfinite(model.cutoff))
        self.assertTrue(model.model.training is False)

    def test_covered_region_does_not_cancel_disjoint_warning(self):
        mask = np.zeros((20, 30), bool)
        mask[1:4, 2:9] = True
        mask[10:15, 10:22] = True
        active = np.zeros_like(mask)
        active[1:4, 2:7] = True
        active[10:15, 10:12] = True
        result = detail.unexplained(mask, active)
        self.assertFalse(result[:4].any())
        self.assertEqual(result.sum(), 60)
        np.testing.assert_array_equal(detail.unexplained(mask, active & False), mask)
