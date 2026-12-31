import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import mark_outline
from normal_parts.material_marks import distinct_masks, excess


class MarkOutlineTests(unittest.TestCase):
    def setUp(self):
        self.area = np.ones((80, 80), bool)
        self.image = np.full((80, 80, 3), 170, "B")
        self.original = np.zeros_like(self.area)
        self.original[39:42, 39:42] = True
        self.hit = ((40, 40, 0), self.image[:33, :21])

    def test_synthetic_changes_are_reproducible(self):
        for a, b in zip(
            *(mark_outline.makecuts([self.image], self.area, 815, 4) for _ in range(2)),
            strict=True,
        ):
            for x, y in zip(a, b, strict=True):
                np.testing.assert_array_equal(x, y)
            self.assertTrue(a[1].any())
            self.assertTrue(a[0][a[1]].mean() < 170)
        self.assertTrue(np.all(self.image == 170))

    def test_only_confirmed_hits_enter_network(self):
        fields = np.zeros((1, 33, 21))
        fields[0, 14:19, 10] = 2
        with patch.object(mark_outline, "logits", return_value=fields) as infer:
            opts = {
                "accepted_hits": [self.hit, self.hit],
                "refiner": (None, 1),
                "area": self.area,
            }
            marks = [(3.0, self.original), (1.0, self.original)]
            self.assertIsNone(excess(marks, (3.0, 1.0), **opts))
            infer.assert_not_called()
            selected = excess(marks, (2.0, 1.0), **opts)
            self.assertEqual(len(infer.call_args.args[1]), 1)
            self.assertEqual(selected.sum(), 5)
            self.assertTrue(selected[40, 38:43].all())

    def test_empty_or_disconnected_output_keeps_original(self):
        fields = np.zeros((1, 33, 21))
        fields[0, :3] = 2
        with patch.object(mark_outline, "logits", return_value=fields):
            selected = excess(
                [(3.0, self.original)],
                (2.0,),
                accepted_hits=[self.hit],
                refiner=(None, 1),
                area=self.area,
            )
            np.testing.assert_array_equal(selected, self.original)

    def test_duplicate_proposals_use_the_winning_patch(self):
        other = (self.hit[0], self.hit[1].copy())
        accepted = []
        with (
            patch(
                "normal_parts.material_marks.ratings", return_value=np.array([1.0, 3.0])
            ),
            patch("normal_parts.material_marks.outline", return_value=self.original),
        ):
            distinct_masks(
                [self.hit, other],
                torch.nn.Identity(),
                self.area,
                2,
                0,
                accepted_hits=accepted,
            )
        self.assertEqual(len(accepted), 1)
        self.assertIs(accepted[0], other)

    def test_scene_forwards_outline_switch(self):
        from pathlib import Path
        from types import SimpleNamespace

        from normal_parts import live_scene

        scene = SimpleNamespace(inventory=SimpleNamespace(mobile=None, layout=None))
        with (
            patch.object(live_scene, "learn", return_value=[scene.inventory]),
            patch.object(live_scene.Scene, "fit", return_value=scene),
            patch.object(live_scene.Grid, "learn"),
            patch.object(live_scene, "load_normals"),
            patch.object(live_scene.Composition, "fit", autospec=True) as fit,
        ):
            live_scene.fit_scenes([Path("synthetic")], 42)
            self.assertTrue(fit.call_args.kwargs["mark_outlines"])
            live_scene.fit_scenes([Path("synthetic")], 42, mark_outlines=False)
            self.assertFalse(fit.call_args.kwargs["mark_outlines"])
