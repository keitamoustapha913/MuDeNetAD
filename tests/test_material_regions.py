import unittest

import numpy as np

from normal_parts.material_regions import discover, features, limits, masks, scores
from normal_parts.material_regions_results import extend


class MaterialRegions(unittest.TestCase):
    def test_texture_split_follows_data(self):
        f = np.zeros((2, 48, 96, 35), dtype="f")
        f[:, 5:43, 10:86, 4] = 0.6
        f[..., 33] = 0.1
        self.assertIsNone(discover(f))
        f[:, :, 48:, 13] = 0.08
        labels = discover(f)
        self.assertEqual(set(np.unique(labels)), {0, 1, 2})
        np.testing.assert_array_equal(discover(f.transpose(0, 2, 1, 3)), labels.T)
        self.assertNotEqual(labels[20, 20], labels[20, 70])

    def test_color_can_stay_constant_when_identity_changes(self):
        im = np.zeros((2, 5, 6, 3), dtype="f")
        im[..., 0] = 0.6
        self.assertEqual(features(im[0]).shape, (5, 6, 35))
        labels = np.zeros((5, 6), int)
        labels[:, 1:3] = 1
        labels[:, 3:] = 2
        fields = np.eye(3)[np.stack([labels, labels])]
        fields[1, :, 1:3] = [0, 0, 1]
        values = scores(im, labels, lambda _: fields)
        color, material, strict = masks(
            labels, values[1], limits(values[:1]), labels.shape
        )
        self.assertFalse(color.any())
        np.testing.assert_array_equal(material, labels == 1)
        np.testing.assert_array_equal(strict, material)
        self.assertEqual(limits(values)[2, 0], 0)

    def test_preserve_prior_and_check_nesting(self):
        base = {"a": (8, [[0, 0]] * 2 + [[1, 4]]), "b": (8, [[0, 0]] * 3)}
        extra = [8, [[0, 0], [6, 9], [5, 7]]]
        record = {
            "areas": [48, 24, 24],
            "limits": [[0.2, 0.3]] * 3,
            "images": {"a": extra, "b": extra},
        }
        rows = extend(base, record)
        self.assertEqual(rows["a"][1], [[1, 4]] * 4)
        self.assertEqual(rows["b"][1][1:], extra[1])
        self.assertEqual(extend(base, None)["b"][1], [[0, 0]] * 4)
        extra[1][2] = [1, 6]
        with self.assertRaises(ValueError):
            extend(base, record)
