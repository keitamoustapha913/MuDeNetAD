import unittest

import numpy as np

from normal_parts import site_profile_texture as texture


class ProfileTextureTest(unittest.TestCase):
    def test_map_failure_preserves_visible_texture(self):
        intact = np.array([[1, 2, 3, 4], [2, 3, 4, 5]], "f")
        edited = np.array([[0, 1, 0, 1], [1, 0, 1, 0]], "f")
        failure = texture.dropout(intact, edited)
        np.testing.assert_array_equal(failure, [[0, 1, 3, 4], [1, 0, 4, 5]])
        self.assertFalse(np.shares_memory(failure, intact))

    def test_compact_objects_and_border_excluded_without_editing_input(self):
        image = np.zeros((192, 256, 3), "B")
        image[20, 40] = image[75, 100] = image[130, 180] = 255
        inner = np.ones(image.shape[:2], bool)
        inner[:40] = False
        points = np.array([[100, 75, 1], [180, 130, 0]], float)
        values = texture.texture(image, points, inner, 6, inner.shape)
        self.assertEqual(values[:100].sum(), 0)
        self.assertGreater(values[130, 180], 0)
        self.assertTrue(inner[75, 100])

    def test_learning_separates_missing_from_unrecognized(self):
        pairs = np.array([[[[6, 8], [28, 8]], [[10, 28], [38, 28]]]], float)
        visible = np.zeros((36, 48), "f")
        visible[8, 6:29] = visible[28, 10:39] = 1
        intact, edited = texture.examples(
            [visible], [visible * 0.8], pairs, visible.shape, 3
        )
        score, floor = texture.train(intact, edited, 42)
        self.assertGreater(floor, score(texture.dropout(intact, edited)).max())
        self.assertGreater(floor, score(intact).max())
        self.assertEqual(edited.shape, (2, 144))

    def test_no_training_correspondence_abstains(self):
        self.assertIsNone(texture.fit([], None, None, [], [], None, 1, None, 42))
