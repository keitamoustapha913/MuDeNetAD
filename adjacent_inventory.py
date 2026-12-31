"""Measure how much of each learned appearance has nearby support."""

import numpy as np

from occupancy_completion import Occupancy, inventory


def adjacent_inventory(weights, labels):
    """Split each cell's mass according to its strongest same-zone neighbor."""
    support = np.zeros_like(weights)
    for axis in (0, 1):
        a = [slice(None), slice(None)]
        b = a.copy()
        a[axis] = slice(None, -1)
        b[axis] = slice(1, None)
        same = (labels[tuple(a)] == labels[tuple(b)])[None, ..., None]
        left, right = (slice(None), *a), (slice(None), *b)
        for dest, src in ((left, right), (right, left)):
            np.maximum(support[dest], weights[src], out=support[dest], where=same)
    linked = weights * support
    return inventory(np.concatenate([weights - linked, linked], axis=-1), labels)


class AdjacentOccupancy(Occupancy):
    def transform(self, data):
        return np.concatenate(
            [
                adjacent_inventory(self.encoder.assign(data[i : i + 32]), self.labels)
                for i in range(0, len(data), 32)
            ]
        )
