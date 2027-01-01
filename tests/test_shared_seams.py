import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_seams import Seams


def scene(turn=0):
    _, x = np.indices((100, 200))
    labels = (x >= 100).astype(int)
    inside = abs(x - 100) > 4
    image = np.full((100, 200, 3), 30, np.uint8)
    image[~inside] = 160
    layout = SimpleNamespace(
        labels=np.rot90(labels, turn), inside=np.rot90(inside, turn), count=2
    )
    return layout, np.rot90(image, turn).copy()


class SeamTest(unittest.TestCase):
    def test_horizontal_and_vertical(self):
        for turn in range(4):
            layout, im = scene(turn)
            model = Seams.learn(layout, [im], [im])
            self.assertEqual(len(model.pairs), 1)
            self.assertFalse(model.predict(im).any())
            self.assertFalse(model.predict(np.roll(im, 2, axis=1)).any())
            damaged = im.copy()
            damaged[~layout.inside] = 30
            # Keep short stubs to anchor registration.
            np.rot90(damaged, -turn)[:10] = np.rot90(im, -turn)[:10]
            predicted = model.predict(damaged)
            self.assertGreater((predicted & ~layout.inside).sum(), 700)
            self.assertFalse((predicted & layout.inside).any())

    def test_validation_vetoes_unreliable_boundary(self):
        layout, im = scene()
        blank = np.full_like(im, 30)
        model = Seams.learn(layout, [im], [blank])
        self.assertFalse(model.predict(blank).any())

    def test_no_evidence(self):
        layout, im = scene()
        self.assertIsNone(Seams.learn(None, [im], [im]))
        self.assertIsNone(Seams.learn(layout, [im], []))
        blank = np.full_like(im, 30)
        self.assertIsNone(Seams.learn(layout, [blank], [blank]))
        layout.inside[:, :100] = False
        self.assertIsNone(Seams.learn(layout, [im], [im]))
