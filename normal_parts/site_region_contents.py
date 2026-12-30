"""Learn conserved contents inside the same regions used by the peer predictor."""

import numpy as np

from . import site_cell_conservation as conserved

POLICIES = (
    "recovery",
    "threshold_fill",
    "sampled_fill",
    "full_fill",
    "threshold_first",
    "sampled_first",
    "full_first",
)


def encode(images, labels):
    grid = labels.reshape(32, 32).repeat(4, 0).repeat(4, 1)
    cells = np.stack([grid == i for i in np.unique(labels)])
    b, g, r = (images.astype("int16") // 32).transpose(3, 0, 1, 2)
    return b * 64 + g * 8 + r, cells


def contents(codes, cells, table, n, m):
    """Decline any estimate that would flag a normal training or validation photo."""
    area = conserved.areas(codes, cells, table)
    typical = np.median(area[:n], axis=0)
    ratio = area / typical.clip(1)
    healthy = ratio[: n + m]
    test = codes[n + m :]
    if (typical < 1).any() or (healthy < 0.5).any() or (healthy > 1.5).any():
        return np.zeros_like(test, bool)
    labels = cells.argmax(0)
    missing = (ratio[n + m :] < 0.5)[:, labels]
    surplus = (ratio[n + m :] > 1.5)[:, labels]
    return missing | (surplus & (table[test] > 0.5))


def compare(images, labels, n, m, seed, *, footprint=False, surfaces=None):
    codes, cells = encode(images, labels)
    sampled = conserved.statistics(codes[:n:6], cells)
    full = conserved.statistics(codes[:n], cells)
    tables = (
        conserved.threshold(sampled),
        conserved.fit(sampled, seed)[0],
        conserved.fit(full, seed)[0],
    )
    masks = np.stack([contents(codes, cells, t, n, m) for t in tables], 1)
    if surfaces is not None:
        from . import site_cell_palette

        area = conserved.areas(codes, cells, tables[-1])
        boxes = site_cell_palette.layout(cells, area, n, n + m)
        if boxes:
            surfaces.update(
                boxes=boxes,
                fields=tables[-1][codes[n + m :]],
                warnings=masks[:, -1],
                typical=np.median(area[:n]),
            )
    if footprint:
        from . import site_cell_footprint

        extra = site_cell_footprint.refine(tables[-1][codes[:n]], cells, masks[:, -1])
        masks = np.concatenate([masks, extra], 1)
    return masks


def combine(previous, counts):
    """Compare using content predictions as fallback and as primary evidence."""
    base = previous[:, None]
    return np.concatenate(
        [
            base,
            np.where(base[:, :, :1] == 0, counts, base),
            np.where(counts[:, :, :1] > 0, counts, base),
        ],
        1,
    )
