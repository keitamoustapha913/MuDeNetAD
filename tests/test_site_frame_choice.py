import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts import site_frame_choice as frames
from normal_parts import site_motion_swap_check as comparison


class FrameChoiceTests(unittest.TestCase):
    def test_attachment_keeps_original_motion_unmodified(self):
        motion = SimpleNamespace(ranker=None)
        original = SimpleNamespace(relative={1: motion})
        model = frames.attach(original, {1: frames.Whole()})
        self.assertIsNone(motion.ranker)
        self.assertIsNot(model.relative, original.relative)
        self.assertEqual(model.relative[1].ranker.scores(None, None, None), (1, 0))

    def test_compare_reviews_early_alarm_once(self):
        def predict(image, link_check):
            return np.ones((3, 4)), ["relative_shift_1"]

        initial = []
        masks = comparison.compare(
            SimpleNamespace(predict=predict), None, {}, review=initial.append
        )
        self.assertEqual(len(initial), 1)
        np.testing.assert_array_equal(initial[0], masks["predictable"])

    def test_accept_only_whole_movement(self):
        moved = SimpleNamespace(predict=lambda im: (np.ones((4, 4)), ["moved_1"]))
        other = SimpleNamespace(predict=lambda im: (np.ones((4, 4)), ["novel_global"]))
        choices = frames.alternatives([moved, other], None, np.zeros((4, 4), bool))
        self.assertEqual(set(choices), {"always_whole"})
        self.assertTrue(choices["always_whole"].all())

    def test_keep_later_corrections_and_untouched_controls(self):
        row = (False, True, 40, 90, 30)
        previous = {42: {"exposed_region": [row, row]}}
        edits = {
            42: {
                0: (40, {"frame_choice": (80, 70)}),
                1: (45, {"frame_choice": (80, 70)}),
            }
        }
        result = frames.extend(previous, edits)[42]
        self.assertEqual(result["frame_choice"], [(False, True, 80, 90, 70), row])
        self.assertEqual(result["always_whole"], [row, row])
        self.assertEqual(previous[42]["exposed_region"], [row, row])
