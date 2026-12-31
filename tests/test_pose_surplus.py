import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import live_composition_check as audit
from normal_parts import pose_surplus as pu
from normal_parts.pose_transfer import scene


def poses(labels, score=1):
    return [
        (k, score, np.array([5, 10 + 15 * i]), np.array([1.0, 0.0]), None)
        for i, k in enumerate(labels)
    ]


class SurplusTests(unittest.TestCase):
    def setUp(self):
        self.row = {s: poses([0, 1, 0]) for s in pu.SEEDS}
        self.sizes = np.array([20.0, 30.0])
        self.blank = np.zeros((64, 64), bool)
        self.revision = SimpleNamespace(
            model=SimpleNamespace(inventory=(0, 1), sizes=self.sizes, span=6),
            direction=SimpleNamespace(
                reference=np.zeros((2, 17, 60)), orient=lambda im, row: row
            ),
            offset=None,
            observe=lambda im: self.row,
        )

    def test_exactly_one_extra_known_type(self):
        expected = Counter([0, 1])
        self.assertEqual(pu.evidence(expected, self.row), (0, 1))
        for labels in ([0, 1], [0, 0], [0, 0, 0], [0, 1, 2], [0, 0, 1, 1]):
            self.assertIsNone(
                pu.evidence(expected, {s: poses(labels) for s in pu.SEEDS})
            )
        self.row[7] = poses([0, 1, 1])
        self.assertIsNone(pu.evidence(expected, self.row))

    def test_threshold_rejects_repeated_healthy_errors(self):
        model = pu.Surplus.fit(self.revision, [self.row])
        self.assertEqual(model.candidates(None, self.row, confirm=False), {})
        self.row[42] = poses([0, 1, 0], score=-1)
        self.assertEqual(
            pu.Surplus.fit(self.revision, []).candidates(None, self.row, confirm=False),
            {},
        )

    def test_outline_contains_interchangeable_parts_only(self):
        widths = [np.array([10, 10, 4, 4, 4]), np.ones(5)]
        mask = pu.render(self.blank.shape, self.row[42], 0, self.sizes, widths)
        self.assertTrue(mask[10, 12] and mask[40, 12])
        self.assertFalse(mask[25, 12])
        self.assertTrue(mask[14, 6])
        self.assertFalse(mask[14, 24])

    def test_contours_must_independently_count_extra_type(self):
        model = pu.Surplus.fit(self.revision, [])
        with (
            patch.object(pu.extent_sets, "proposals", return_value=[]),
            patch.object(pu, "groups") as group,
        ):
            group.return_value = [(0, []), (1, [])]
            self.assertIs(
                model.predict(self.blank, self.blank, 42, exchanges=False), self.blank
            )
            group.return_value = [(0, []), (0, [])]
            self.assertTrue(model.predict(self.blank, self.blank, 42).any())

    def test_target_has_no_effect_on_image(self):
        a, b = scene(404, [100, 100, 130], mark=100)
        c, d = scene(404, [100, 100, 130])
        np.testing.assert_array_equal(a, c)
        self.assertFalse(d.any())
        self.assertTrue(b.any())
        self.assertTrue((a[b] > 34).all())

    def test_replay_preserves_rejected_predictions_and_validates_controls(self):
        base = {"product": {"image": (10, [[2, 8]])}}
        sample = [
            False,
            {"42": [[10, 7, 9], [10, 9, 10]], "7": [[10, 6, 9], [10, 8, 11]]},
        ]
        with patch.object(audit, "read", return_value={"product": {"image": sample}}):

            def replay(**kwargs):
                return audit.surplus_rows(base, 42, **kwargs)["product"]["image"][1][-1]

            self.assertEqual(replay(), [2, 8])
            self.assertEqual(replay(confirm=False), [9, 10])
            sample[0] = True
            self.assertEqual(replay(constant=True), [7, 9])
            sample[1]["7"][0][1] = 11
            with self.assertRaises(ValueError):
                replay()

    def test_shortage_and_exchange_reuse_one_observation(self):
        from unittest.mock import Mock

        row = {s: poses([1]) for s in pu.SEEDS}
        self.revision.observe = Mock(return_value=row)
        self.revision.predict = Mock(side_effect=lambda im, prior, seed, row: prior)
        model = pu.Surplus.fit(self.revision, [])
        region = np.ones_like(self.blank)
        shortage = {s: (2, (region, region)) for s in pu.SEEDS}
        image = np.zeros((*region.shape, 3), "B")
        result = model.predict(image, self.blank, 42, shortage=shortage)
        self.assertTrue(result.all())
        self.revision.observe.assert_called_once_with(image)
        self.assertIs(self.revision.predict.call_args.kwargs["row"], row)
