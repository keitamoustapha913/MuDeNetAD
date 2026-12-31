import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts import contact_learning as cl
from normal_parts.contact_learning_results import compare


class TestContactLearning(unittest.TestCase):
    def test_geometry_is_scale_invariant(self):
        for size in (1, 100):
            geom = cl.geometry(np.array([1.0, 1.45]) * size)
            self.assertEqual(geom, (13, 15, 37, slice(32, 56)))
        for ratio in (1.01, 2.4):
            self.assertIsNone(cl.geometry(np.array([1, ratio])))

    def test_compact_retrieval(self):
        im = np.zeros((100, 100, 3), "B")
        cv.circle(im, (30, 30), 15, (220, 220, 220), 4)
        cv.rectangle(im, (65, 20), (70, 60), (255, 255, 255), -1)
        parts = list(cl.compact(im, 32, 13, 15))
        self.assertTrue(parts)
        for part in parts:
            self.assertEqual(part.shape, (13, 15))
            self.assertEqual(part[6, 7], 0)
            self.assertGreater(part.max(), 0)

    def test_recognize_contact_in_new_crops(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        shape = cl.geometry(np.array([100, 145]))
        x = torch.zeros(16, 2, 17, 60) - 0.7
        x[:, :, 7:10, 5:37] = 0.7
        x[:, 1, 7:10, 37:52] = 0.7
        q = torch.zeros(16, 13, 15) - 0.7
        q[:, 1:12, 1:14] = 0.7
        q[:, 3:10, 3:12] = -0.7
        saved = x.clone()
        rng = torch.get_rng_state()
        net = cl.train(x, q, shape, 42, "contact")
        self.assertTrue(torch.equal(x, saved))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        probe = x[0].clone()
        probe[0, 2:15, 37:52] = q[0]
        scores = cl.score([net], probe * 0.84, shape[-1])
        self.assertGreater(scores[0, 0], 0)
        self.assertLess(scores[1, 0], 0)

    def test_replacement_does_not_inherit_the_manual_mask(self):
        base = {"a": (10, [[0, 0], [6, 9]]), "b": (10, [[1, 2], [1, 2]])}
        row = [[0, 1, 2], 10, 7, 9]
        run = {"targets": [1, 1], "limits": [0, 0, 0], "images": {"a": row, "b": row}}
        record = {"training": 12, "validation": 5, "components": 12, "42": run}
        rows = compare(base, record, 42)
        self.assertEqual(rows["a"][1], [[6, 9], [0, 0], [0, 0], [7, 9], [7, 9]])
        self.assertEqual(rows["b"][1], [[1, 2]] * 5)
        self.assertEqual(compare(base, None, 42)["a"][1][-1], [0, 0])
        for bad in [
            [[1, 2, float("nan")], 10, 7, 9],
            [[1, 2, 3], 11, 7, 9],
            [[1, 2, 3], 10, 7, 5],
            [[0, 0, 0], 10, 7, 9],
        ]:
            run["images"]["a"] = bad
            with self.assertRaises(ValueError):
                compare(base, record, 42)
