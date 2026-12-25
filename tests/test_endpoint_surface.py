import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.endpoint_surface import EndpointSurface, Pattern, fit, transform
from normal_parts.landmark_pair import LandmarkPair


class EndpointTest(unittest.TestCase):
    @staticmethod
    def example(count=3):
        im = np.zeros((96, 96, 3), np.uint8)
        im[8:88, 25:90, 1] = 200
        for y in np.linspace(8, 88, count + 1)[1:-1]:
            im[int(y) - 1 : int(y) + 1] = 0
        return im

    def test_discovers_number_of_repeating_bands(self):
        for count in (2, 3, 4, 5):
            im = self.example(count)
            model = Pattern.learn([im] * 9)
            self.assertEqual(len(model.regions), count)
            self.assertTrue((model.strength(im) > 0.95).all())
            im[8 : 8 + 80 // count] = 0
            self.assertLess(model.strength(im)[0], 0.1)
            self.assertTrue((model.strength(im)[1:] > 0.95).all())

    def test_uninformative_appearance_abstains(self):
        self.assertIsNone(Pattern.learn([]))
        self.assertIsNone(Pattern.learn([np.zeros((96, 96, 3))] * 10))

    def test_mirror_in_rotated_frame(self):
        box = np.array([50, 80, 40, 60, 90])
        points = np.array([[0, 0.5], [1, 0.5]])
        np.testing.assert_allclose(transform(box, 0, points), [[50, 60], [50, 100]])
        np.testing.assert_allclose(transform(box, 1, points), [[50, 100], [50, 60]])

    def test_local_and_whole_masks_differ(self):
        model = Pattern.learn([self.example()] * 9)
        box = np.array([60.0, 60.0, 96.0, 96.0, 0.0])
        partial = np.zeros((120, 120), np.uint8)
        whole = partial.copy()
        self.assertEqual(
            model.mark(partial, box, 0, np.array([False, True, False])), "endpoint_part"
        )
        self.assertEqual(
            model.mark(whole, box, 0, np.ones(3, bool)), "endpoint_appearance"
        )
        self.assertTrue(partial[60, 60])
        self.assertFalse(partial[30, 60])
        self.assertTrue(whole[30, 60])
        self.assertTrue((partial <= whole).all())

    def test_vertical_projection_and_rejection(self):
        detector = EndpointSurface()
        detector.vertical = True
        detector.limit = 0.6
        detector.observe = Mock(return_value=[])
        im = np.zeros((150, 100, 3), np.uint8)
        self.assertIsNone(detector.predict(im))
        pattern = Pattern.learn([self.example()] * 9)
        detector.observe.return_value = [
            (np.array([60.0, 50.0, 50.0, 50.0, 0.0]), pattern, np.zeros(3))
        ]
        mask, _ = detector.predict(im)
        self.assertEqual(mask.shape, im.shape[:2])
        self.assertTrue(mask[60, 49])

    def test_network_training_and_abstention(self):
        images = np.zeros((2, 160, 160, 3), np.uint8)
        self.assertIsNone(fit(images, 42, 18, 8, steps=1))
        with patch(
            "normal_parts.endpoint_surface.sample",
            return_value=np.zeros((80, 80, 2), np.uint8),
        ):
            model = fit(images, 42, 18, 8, steps=1)
        self.assertEqual(model.raw(np.zeros((80, 80, 1), np.uint8)).shape, (40, 40))

    def test_appearance_precedes_pose_when_landmarks_fail(self):
        pair = LandmarkPair()
        pair.endpoints = Mock()
        pair.endpoints.predict.return_value = (None, "endpoint_part")
        self.assertEqual(pair.predict(None)[1], "endpoint_part")


class AttachmentTest(unittest.TestCase):
    def test_attachment_uses_local_height(self):
        from normal_parts.endpoint_surface import attachment_difference

        boxes = np.array([[10, 10, 10, 10, 0], [40, 20, 10, 10, 0]])
        mask = np.zeros((40, 60), bool)
        mask[11, 15:20] = True
        mask[21, 30:35] = True
        self.assertEqual(attachment_difference(boxes, mask, 5), 0)
        mask[21, 30:35] = False
        self.assertIsNone(attachment_difference(boxes, mask, 5))
        mask[25, 30:35] = True
        self.assertEqual(attachment_difference(boxes, mask, 5), 4)
        self.assertIsNone(attachment_difference(boxes[:1], mask, 5))

    def test_rotation_compensates_shift(self):
        from normal_parts.endpoint_surface import attachment_difference

        boxes = np.array([[10, 10, 10, 10, 45], [40, 20, 10, 10, 0]])
        mask = np.zeros((40, 60), bool)
        mask[15:20, 15:20] = np.eye(5)
        mask[20, 30:35] = True
        self.assertAlmostEqual(attachment_difference(boxes, mask, 5), 0)

    def test_extra_localizes_middle_only(self):
        model = EndpointSurface()
        model.vertical = False
        boxes = np.array(
            [[10, 10, 10, 10, 0], [30, 20, 10, 10, 0], [50, 10, 10, 10, 0]]
        )
        image = np.zeros((40, 60, 3), np.uint8)
        self.assertIsNone(model.extra(image, boxes[:2]))
        mask, event = model.extra(image, boxes)
        self.assertEqual(event, "extra_support")
        self.assertTrue(mask[20, 30])
        self.assertFalse(mask[10, 10] or mask[10, 50])


class SeparationTest(unittest.TestCase):
    def test_spread_sections_lower_continuity(self):
        im = EndpointTest.example(2)
        model = Pattern.learn([im] * 9)
        normal = model.continuity(im)
        im[44:52] = 0
        self.assertLess(model.continuity(im), normal)
        self.assertTrue((model.strength(im) > 0.8).all())

    def test_silhouette_refinement_uses_outer_edge(self):
        detector = EndpointSurface()
        detector.vertical = False
        detector.limit = 0.6
        detector.gap_limit = 0.3
        detector.typical_width = 80
        detector.max_width = 90
        pattern = Mock()
        pattern.strength.return_value = np.ones(2)
        pattern.continuity.return_value = 1
        box = np.array([100.0, 60.0, 110.0, 90.0, 0.0])
        detector.observe = Mock(return_value=[(box, pattern, np.zeros(2))])
        with patch("normal_parts.endpoint_surface.patch") as extract:
            self.assertIsNone(detector.predict(np.zeros((120, 180, 3), np.uint8)))
            np.testing.assert_array_equal(
                extract.call_args.args[1], [85, 60, 80, 90, 0]
            )
        self.assertEqual(box[2], 110)
