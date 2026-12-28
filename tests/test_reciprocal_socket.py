import unittest

import numpy as np
import torch

from normal_parts import reciprocal_socket as socket


class SocketTest(unittest.TestCase):
    def test_attachment_row_only_supplies_a_label(self):
        image = np.random.default_rng(42).integers(
            256, size=(240, 200, 3), dtype=np.uint8
        )
        frame = np.array([110, 120, 110, 1, 1, 0.5], float)
        patch, distance, valid = socket.sample(image, frame, 9)
        frame[1] += 12
        changed, new_distance, new_valid = socket.sample(image, frame, 9)
        np.testing.assert_array_equal(changed, patch)
        np.testing.assert_array_equal(new_valid, valid)
        np.testing.assert_allclose(new_distance, distance - 12)

    def test_window_tracks_discriminative_region(self):
        delta = np.tile(np.arange(-30, 31, 3), (10, 1))
        valid = np.ones_like(delta, bool)
        data = np.zeros((*delta.shape, 30, 3), np.uint8)
        self.assertIsNone(socket.window(data, delta, valid, 9))
        data[:, :, 6:13, 0] = (abs(delta) <= 6)[:, :, None] * 120
        np.testing.assert_array_equal(socket.window(data, delta, valid, 9), [6, 13])
        np.testing.assert_array_equal(
            socket.window(data[:, :, ::-1], delta, valid, 9), [17, 24]
        )

    def test_position_depends_on_opposite_attachment(self):
        frame = np.array([110, 120, 110, 0, 1, 0.5], float)
        partner = frame.copy()
        view = np.zeros((240, 320), bool)
        socket.place(view[:, ::-1], frame, partner, 9, np.array([12, 18]))
        y, x = np.where(view)
        self.assertAlmostEqual(y.mean(), 120)
        self.assertGreater(x.min(), 160)
        partner[1] += 15
        other = np.zeros_like(view)
        socket.place(other[:, ::-1], frame, partner, 9, np.array([12, 18]))
        np.testing.assert_array_equal(other, np.roll(view, 15, axis=0))

    def test_calibration_abstains_if_a_healthy_frame_is_missing(self):
        raw = np.zeros((240, 320, 3), np.uint8)
        frames = np.ones((10, 2, 6))
        frames[0, 0] = np.nan
        self.assertEqual(
            socket.compare([raw] * 8, [raw], [raw], False, frames, 9, [False], 42), {}
        )

    def test_test_data_and_labels_do_not_change_fit(self):
        patches = np.random.default_rng(7).integers(
            256, size=(12, 67, 6, 3), dtype=np.uint8
        )
        delta = np.tile(np.arange(-99, 100, 3), (12, 1))
        valid = np.ones_like(delta, bool)
        state = torch.get_rng_state()
        first = socket.predict(patches, delta, valid, 10, 9, 42, steps=4)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        patches[-1] = 0
        delta[10:] = 100
        second = socket.predict(patches, delta, valid, 10, 9, 42, steps=4)
        np.testing.assert_array_equal(first[:-1], second[:-1])
