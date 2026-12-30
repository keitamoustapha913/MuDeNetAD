import unittest

import numpy as np

from normal_parts.area_landmarks import thumbnail
from normal_parts.paired_links import fit, measure, orientation
from normal_parts.paired_links_results import extend


def scene(color):
    im = np.zeros((160, 320, 3), np.uint8)
    im[50:100, 40:70, 2] = 255
    im[50:100, 250:280, 2] = 255
    im[72:77, 70:250] = color
    return im


class PairedLinks(unittest.TestCase):
    def test_find_pair_axis(self):
        im = thumbnail(scene((0, 0, 0)))
        self.assertEqual(orientation([im] * 6), (0, 1.0))
        self.assertEqual(orientation([np.rot90(im)] * 6), (1, 1.0))
        self.assertIsNone(orientation([im * 0] * 6))

    def test_light_link_and_missing_link(self):
        for color, n in [((0, 0, 0), 0), ((255, 255, 255), 1), ((255, 25, 40), 1)]:
            im = scene(color)
            ends, tracks, _ = measure(im, thumbnail(im))
            self.assertEqual(len(tracks), n)
            np.testing.assert_allclose(ends[:, 0], [69, 250], atol=2)

    def test_learn_offsets_from_normal_images(self):
        def observation(height, dy, other):
            ends = np.array([[69, 60, 60 + height], [250, 60, 60 + height]])
            pos = 60 + height / 2 + np.array([dy, other])
            color = np.array([height * 3, 40, 0])
            strip = np.zeros((160, 170), bool)
            strip[72:77] = True
            return ends, [(pos, color)], strip

        data = [observation(h, d, d) for h in (30, 50) for d in (-10, 0, 10)] * 8
        self.assertIsNone(fit(data, [None], 42))
        infer, _, _ = fit(data, data[:6], 42)
        self.assertIsNone(infer(data[0]))
        kind, mask = infer(observation(30, -10, 10))
        self.assertEqual(kind, 2)
        self.assertTrue(mask[75, 150])
        self.assertFalse(mask[75, 10])

    def test_candidate_routing(self):
        base = {"a": (5, [[0, 0]]), "b": (5, [[1, 2]])}
        r = {
            "turn": 0,
            "rate": 1,
            "limits": [2, 3],
            "thickness": 5,
            "images": {"a": [1, 5, 4, 7], "b": [0, 5, 3, 6]},
        }
        rows = extend(base, r)
        self.assertEqual(rows["a"][1], [[0, 0], [0, 0], [4, 7], [0, 0], [4, 7]])
        self.assertEqual(rows["b"][1], [[1, 2]] * 5)
        r["images"]["a"][2] = 6
        with self.assertRaises(ValueError):
            extend(base, r)
