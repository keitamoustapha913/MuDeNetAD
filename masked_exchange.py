"""Intervene on entire learned regions to test prediction across spatial gaps."""

import cv2 as cv
import numpy as np
import torch


def outside(mask, margin):
    kernel = np.ones((2 * margin + 1, 2 * margin + 1), "uint8")
    return cv.dilate(mask.astype("uint8"), kernel) == 0


@torch.no_grad()
def intervention(model, data, margin):
    """Predict each whole group from other groups, then test cross-image swaps."""
    labels = model.groups()
    x = (
        torch.as_tensor(data, dtype=torch.float32).flatten(1, 2) - model.mean
    ) / model.scale
    results = {}
    for group in np.unique(labels):
        target = labels == group
        visible = outside(target, margin)
        if not visible.any():
            continue
        selected = torch.from_numpy(target.flatten())
        pred = model(x, torch.from_numpy(visible.flatten()))[:, selected]
        observed = x[:, selected]
        genuine = (observed - pred).square().mean((1, 2))
        # Permuting the target across photos leaves its marginal distribution unchanged.
        exchanged = (observed.roll(1, 0) - pred).square().mean((1, 2))
        baseline = observed.square().mean((1, 2))
        results[int(group)] = {
            "area": int(target.sum()),
            "visible": int(visible.sum()),
            "genuine": genuine.numpy(),
            "exchange": exchanged.numpy(),
            "baseline": baseline.numpy(),
        }
    return results


def measurement(valid, test):
    rows = {}
    for group, record in valid.items():
        check = test[group]
        if record["area"] != check["area"] or record["visible"] != check["visible"]:
            raise ValueError("Region assignment changed")
        threshold = float(record["genuine"].max())
        rows[group] = {
            "area": record["area"],
            "visible": record["visible"],
            "cutoff": threshold,
            "validation_gain": float(
                record["baseline"].mean() - record["genuine"].mean()
            ),
            "real": float(check["genuine"].mean()),
            "shuffled": float(check["exchange"].mean()),
            "mean": float(check["baseline"].mean()),
            "normal_alarms": int((check["genuine"] > threshold).sum()),
            "exchange_alarms": int((check["exchange"] > threshold).sum()),
        }
    return rows
