"""Use exceptional texture responses to review otherwise empty predictions."""

import numpy as np

from . import site_global_density as density

METHODS = ("item_density", "lower_margin", "higher_margin", "density_review")
MARGINS = (1.75, 2.25, 2.0)


def options(raw, ceiling, shape):
    peak = raw.max()
    if ceiling <= 0 or peak <= min(MARGINS) * ceiling:
        return {}
    outline = density.mask(raw, peak / 3, shape)
    return {
        method: outline
        for method, margin in zip(METHODS[1:], MARGINS, strict=True)
        if peak > ceiling * margin
    }


def review(rows, ids, fields, ceiling, shape, truth):
    results = {key: list(rows) for key in METHODS}
    for i, raw in zip(ids, fields, strict=True):
        row = rows[i]
        if row[2]:
            continue
        masks = options(raw, ceiling, shape)
        if not masks:
            continue
        target = None if row[0] else truth(i)
        for key, mask in masks.items():
            overlap = 0 if target is None else int((mask & target).sum())
            results[key][i] = (*row[:2], int(mask.sum()), row[3], overlap)
    return results


def extend(root, previous):
    from localization_metrics import load_mask

    from .data import read
    from .site_item_density import fit

    train = sorted((root / "train/good").glob("*.png"))
    validation = sorted((root / "validation/good").glob("*.png"))
    paths = sorted(root.glob("test/*/*.png"))
    shape = read(train[0]).shape[:2]
    bank = np.stack([density.grid(read(p)) for p in train[::12]])

    def truth(i):
        p = paths[i]
        return load_mask(root, p.parent.name, p, shape)

    result = {}
    for seed, methods in previous.items():
        rows = methods[METHODS[0]]
        if len(rows) != len(paths):
            raise ValueError("Prediction count differs from test collection")
        model = fit(bank, seed)
        calibration = density.evaluate(map(read, validation + train[1::12]), model)
        ceiling = max(raw.max() for raw in calibration)
        ids = [i for i, row in enumerate(rows) if not row[2]]
        fields = density.evaluate((read(paths[i]) for i in ids), model)
        result[seed] = review(rows, ids, fields, ceiling, shape, truth)
    return result
