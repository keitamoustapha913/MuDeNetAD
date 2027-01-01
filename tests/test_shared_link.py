import unittest

import numpy as np

from normal_parts.shared_link import Link, profile


class Pair:
    level = 100

    def points(self, image):
        return np.array([[30.0, 40.0], [130.0, 40.0]])


def scene(width, channel):
    image = np.zeros((80, 160, 3), np.uint8)
    for x in (30, 130):
        image[40 - width // 2 : 40 + width // 2, x - 9 : x + 9, 2] = 255
    image[38:42, 39:121, channel] = 200
    return image


class TestLink(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images = [scene(20, 0), scene(40, 1)] * 6
        cls.model = Link.learn(Pair(), cls.images, cls.images[:2], 42)

    def test_learned_dependency(self):
        prior = np.zeros((80, 160), bool)
        for im in self.images[:2]:
            self.assertFalse(
                self.model.options(profile(Pair(), im), prior)["complete"].any()
            )
        s = profile(Pair(), scene(40, 0))
        masks = self.model.options(s, prior)
        self.assertTrue(masks["width"][40, 80])
        self.assertTrue(masks["width"][55, 30])
        self.assertFalse(prior.any())

    def test_preserve_unknown_and_whole_assembly(self):
        prior = np.ones((80, 160), bool)
        s = profile(Pair(), scene(40, 0))
        self.assertTrue(self.model.options(s, prior)["complete"].all())
        prior[0] = False
        s.color[:] = 0
        for obs in (None, s):
            np.testing.assert_array_equal(
                self.model.options(obs, prior)["complete"], prior
            )

    def test_disabled_on_missing_healthy_evidence(self):
        self.assertIsNone(Link.learn(None, self.images, self.images, 7))
        self.assertIsNone(
            Link.learn(Pair(), self.images, [np.zeros_like(self.images[0])], 7)
        )

    def test_misalignment(self):
        s = profile(Pair(), self.images[0])
        s.exits = np.array([-5.0, 5.0])
        prior = np.zeros((80, 160), bool)
        masks = self.model.options(s, prior)
        self.assertTrue(masks["aligned"][36, 80])
        self.assertFalse(masks["bridge"].any())
