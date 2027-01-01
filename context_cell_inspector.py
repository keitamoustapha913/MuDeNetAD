"""Fit normal cell appearance and inventory networks for single-image inspection."""

import numpy as np

import context_cells as appearance
import context_pairs as inventory
from context_density import project
from context_region import RegionRule


class CellInspector:
    def __init__(self, train, valid, seed):
        self.shape = train.shape[1:3]
        self.layout = appearance.discover(train)
        if self.layout is None:
            raise ValueError("No compatible lattice")
        self.count = int(np.prod([len(axis) - 1 for axis in self.layout[0]]))
        bank, held = [
            appearance.collect(images, self.layout, rotate=False)[0]
            for images in (train, valid)
        ]
        if len(bank) != len(train) * self.count or len(held) != len(valid) * self.count:
            raise ValueError("Inconsistent normal occupancy")
        self.ref = appearance.reference(bank)
        self.net = appearance.learn(bank, self.ref, seed)
        self.rule = RegionRule(
            np.stack(list(appearance.fields(held, self.ref, self.net))), False
        )
        self.counter = inventory.learn(inventory.cells(train, self.layout)[0], seed)
        self.limit = max(
            0.0,
            float(
                inventory.scores(
                    self.counter, inventory.cells(valid, self.layout)[0]
                ).max()
            ),
        )

    def predict(self, image, output_shape):
        if image.shape[:2] != self.shape:
            raise ValueError("Unexpected frame size")
        batch = image[None]
        tiles, areas, positions = inventory.cells(batch, self.layout)
        if (areas < 3).any():
            mask = np.zeros(self.shape, bool)
            for area, (_, (l, t, r, b)) in zip(areas, positions, strict=True):
                if area < 3:
                    mask[t:b, l:r] = True
            return project(mask, output_shape)
        flags = inventory.scores(self.counter, tiles) > self.limit
        extra = inventory.localize(batch, self.layout, positions, flags)[1]
        if 0 in extra and extra[0].any():
            return project(extra[0], output_shape)
        views, sites = appearance.collect(batch, self.layout, rotate=False)
        mask = np.zeros(self.shape, bool)
        for (_, cell, matrix), field in zip(
            sites, appearance.fields(views, self.ref, self.net), strict=True
        ):
            part = self.rule.predict(field)
            if part.any():
                mask |= appearance.restore(self.shape, cell, matrix, part)
        return project(mask, output_shape)
