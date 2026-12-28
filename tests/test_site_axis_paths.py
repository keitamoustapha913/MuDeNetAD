import unittest

import torch

from normal_parts.site_axis_paths import PathDecoder, bend


class AxisPathsTest(unittest.TestCase):
    def test_bent_and_erased_ends(self):
        images = torch.zeros(2, 1, 29, 57)
        images[:, :, 14, 27:54] = 1
        changed, masks = bend(
            images,
            torch.full((2, 1, 1), 26),
            torch.full((2, 1, 1), torch.pi / 4),
            torch.full((2, 1, 1), 53),
            torch.tensor([False, True]).view(2, 1, 1),
        )
        self.assertEqual(masks[:, 14, 36].tolist(), [1, 1])
        self.assertEqual(masks[:, 24, 36].tolist(), [1, 0])
        self.assertFalse(masks[:, 19, 36].any())
        self.assertFalse(masks[:, 14, 54].any())
        self.assertGreater(changed[0, 0, 24, 36].item(), 0.99)
        self.assertFalse(changed[1].any())

    def test_output_preserves_crop_and_gradient(self):
        crop = torch.ones(2, 1, 29, 57, requires_grad=True)
        field = PathDecoder()(crop)
        self.assertEqual(field.shape, crop.shape)
        field.mean().backward()
        self.assertTrue(torch.isfinite(crop.grad).all())

    def test_no_contrast(self):
        self.assertIsNone(PathDecoder.fit(torch.zeros(5, 1, 29, 57), 42))
