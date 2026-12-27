"""Estimate local sensitivity to known contrast reductions on healthy examples."""

import numpy as np
import torch

from . import quiet_patch
from .site_cover import response


@torch.no_grad()
def practice(model, images):
    center, spread, net = model.state
    signals = []
    for im in images:
        base = np.expm1(quiet_patch.texture(im))
        edits = []
        for scale in (0.35, 0.5, 0.65):
            x = quiet_patch.features(
                np.log1p(base * np.array([scale, 0.8], "f")), center, spread
            )
            field = net(torch.from_numpy(x)).squeeze(-1).numpy()
            maps = model.maps(field)
            edits.append(
                np.minimum(
                    maps["detail"] / max(1e-6, model.limits["detail"]),
                    maps["relative"] / max(1e-6, model.limits["relative"]),
                )
            )
        signals.append(edits)
    return np.mean(np.stack(signals) > 1, axis=0)


def scores(model, images, photos):
    rates = practice(model, images)
    out = {}
    for k, im in photos:
        maps = model.maps(response(im, model.state))
        joint = np.minimum(
            maps["detail"] / max(1e-6, model.limits["detail"]),
            maps["relative"] / max(1e-6, model.limits["relative"]),
        )
        if joint.max() > 1:
            y, x = np.unravel_index(joint.argmax(), joint.shape)
            out[k] = rates[:, y, x].tolist()
    return out
