import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.shared_offset import GRID, Reference, SharedOffset, ShiftNet, training
from normal_parts.shared_offset_check import measure, run


class SharedOffsetTests(unittest.TestCase):
    def test_grid_axis_order_and_shift(self):
        image = np.random.default_rng(42).integers(
            256, size=(24, 24, 3), dtype=np.uint8
        )
        ref = Reference.learn([image] * 8)
        view = np.roll(image, (1, -2), axis=(0, 1))
        fields = ref.fields([view])
        self.assertEqual(fields.shape, (1, 4, 9, 9))
        self.assertEqual(GRID[fields[0, 2].argmax()].tolist(), [-2, 1])
        self.assertGreater(float(fields[0, 2].max()), 0.9999)

    def test_constant_patches(self):
        blank = np.zeros((24, 24, 3), np.uint8)
        with self.assertRaises(ValueError):
            Reference.learn([blank])
        self.assertTrue((Reference.learn([blank] * 8).fields([blank]) == 0).all())

    def test_scale_and_nonmutation(self):
        ref = Mock()
        net = Mock(return_value=torch.tensor([[2.0, -3.0]]))
        model = SharedOffset(ref, net)
        self.assertIsNone(model.refine(None, None))
        rows = np.array([[45, 43, 16]])
        actual = model.refine(np.zeros((96, 96, 3), np.uint8), rows)
        np.testing.assert_array_equal(actual, [[49, 37, 16]])
        np.testing.assert_array_equal(rows, [[45, 43, 16]])

    def test_training_separates_reference_images(self):
        parts = Mock()
        parts.locate.return_value = np.tile([12.0, 12.0, 8.0], (4, 1))
        blank = np.zeros((24, 24, 3), np.uint8)
        noisy = np.random.default_rng(2).integers(256, size=blank.shape, dtype=np.uint8)
        ref, (x, y) = training(parts, [blank] * 2 + [noisy] * 4, 17)
        self.assertEqual(y.shape, (32, 2))
        self.assertEqual(len(ref.templates), 8)
        self.assertTrue((x == 0).all())

    def test_rng_and_determinism(self):
        data = [(torch.ones(5, 4, 9, 9), torch.ones(5, 2))]
        state = torch.get_rng_state()
        a, b = [ShiftNet.fit(data, 7, steps=2) for _ in range(2)]
        torch.testing.assert_close(torch.get_rng_state(), state)
        torch.testing.assert_close(a(data[0][0]), b(data[0][0]))

    def test_camera_compares_two_refinements(self):
        a, b = torch.zeros(1, 4, 9, 9), torch.ones(1, 4, 9, 9)

        def net(x):
            return torch.tensor([[2.0, 1.0]]) if x is a else torch.tensor([[1.0, 3.0]])

        data = ((a, b), torch.tensor([[1.0, -2.0]]), torch.zeros(2, 1, 2))
        scores = measure(data, net, net, 1)["errors"]
        self.assertEqual(scores["shared"][0], 0)
        self.assertGreater(scores["none"][0], 0)

    def test_leave_out_excludes_target(self):
        cases = [
            {
                "examples": (torch.tensor([i]), torch.tensor([i])),
                "radius": 1,
                "validation": 0,
                "test": 0,
                "camera": 0,
            }
            for i in range(3)
        ]
        with (
            patch("normal_parts.shared_offset_check.prepare", side_effect=cases),
            patch.object(ShiftNet, "fit") as fit,
            patch("normal_parts.shared_offset_check.measure"),
            patch("normal_parts.shared_offset_check.scale"),
        ):
            run([Path(str(i)) for i in range(3)], 42)
        self.assertEqual(
            [[int(x[0][0]) for x in call.args[0]] for call in fit.call_args_list],
            [[0, 1, 2], [1, 2], [0, 2], [0, 1]],
        )

    def test_equal_weight_across_categories(self):
        from normal_parts.shared_offset_results import METHODS, TASKS, summarize

        products = {
            n: {
                "queries": 4,
                "radius": 3,
                **{
                    task: {"count": n, "errors": {m: [n, n, n] for m in METHODS}}
                    for task in TASKS
                },
            }
            for n in (1, 9)
        }
        self.assertEqual(summarize(products)["camera"]["shared"], 5)
        del products[1]["test"]["errors"]["held"]
        with self.assertRaises(ValueError):
            summarize(products)
