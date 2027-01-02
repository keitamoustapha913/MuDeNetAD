import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import shared_chroma_context as context


class ChromaContextTest(unittest.TestCase):
    def test_gray_reflection_does_not_add_chroma(self):
        image = np.zeros((40, 60, 3), np.uint8)
        image[8:24] = 255
        np.testing.assert_array_equal(context.chroma(image), 0)
        image[8:24, :, 0] = 0
        self.assertEqual(context.chroma(image).max(), 255)

    def test_growing_only_reaches_connected_material(self):
        excess = np.float32([[0, 9, 5, 0, 6], [0, 0, 0, 0, 6]])
        np.testing.assert_array_equal(
            context.outline(excess, excess > 8, 8, excess.shape),
            [[0, 1, 1, 0, 0], [0, 0, 0, 0, 0]],
        )

    def test_warning_requires_both_signals_at_the_same_position(self):
        model = context.Review(None, [None, None], np.array([5, 3, 3]))
        maps = np.float32([[[6, 0, 0]], [[1, 8, 0]], [[4, 0, 0]]])
        with patch.object(context, "evidence", return_value=maps):
            result = model.options(None, np.zeros((1, 3), bool))
        self.assertTrue(result["color"].any())
        self.assertFalse(result["shuffle"].any())
        self.assertTrue(result["mixture"].any())

    def test_existing_outline_is_immutable(self):
        base = Mock()
        base.predict.return_value = np.eye(4, dtype=bool)
        model = context.Inspector(base, context.Review(None, [None], None))
        self.assertIs(model.predict(None), base.predict.return_value)

    def test_calibration_uses_extra_photos_without_refitting_base(self):
        with (
            patch.object(context.Previous, "learn") as base,
            patch.object(context.Review, "learn") as review,
        ):
            context.Inspector.learn([], list(range(98)), [100], 7, extra=[99])
            self.assertEqual(base.call_args.args[1], list(range(96)))
            self.assertEqual(list(review.call_args.args[1]), [96, 97, 99, 100])
            self.assertFalse(review.call_args.kwargs["compare"])

    def test_equal_limit_abstains_in_live_mode(self):
        model = context.Review(None, [None], np.array([5, 3]))
        with patch.object(context, "evidence", return_value=np.float32([[[6]], [[3]]])):
            out = model.options(None, np.zeros((1, 1), bool))
        self.assertFalse(out["shuffle"].any())
        self.assertNotIn("mixture", out)
