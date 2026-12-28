"""Transfer a frozen color predictor between independently discovered geometries."""

import numpy as np
import torch

from .site_color_selection import select
from .site_pallor import features, learners


def samples(images):
    rng = np.random.default_rng(13)
    rows = []
    for image in images:
        h, w = image.shape[:2]
        y, x = rng.integers([h - 63, w - 63])
        predictors, spread = features(image[y : y + 64, x : x + 64])
        r, c = rng.integers(10, 54, (2, 256))
        rows.append(np.column_stack([predictors[r, c], spread[r, c]]))
    return np.vstack(rows)


def encode(x, mode):
    if mode == "full" or mode in RAW:
        return x
    values = x.copy()
    if mode == "positive":
        values[..., 2] = np.maximum(x[..., 2] - x[..., 1], 0)
    else:
        values[..., 2] = 0 if mode == "hidden" else x[..., 2] >= 1
    return values


class Predictor(torch.nn.Module):
    def __init__(self, net, mode):
        super().__init__()
        self.net = net
        self.mode = mode

    def forward(self, encoded):
        out = self.net(encoded)
        return out + encoded[..., :1] if self.mode in CORRECTIONS else out

    def inputs(self, x):
        return encode(x, self.mode)


RESIDUALS = ("residual", "positive")
RAW = ("shallow", "shallow_delta", "deep", "deep_delta")
CORRECTIONS = (*RESIDUALS, "shallow_delta", "deep_delta")
MODES = ("full", "hidden", "clip", *RESIDUALS, *RAW)
OUTPUTS = (*MODES, "selected")


def fit(rows, seed, mode):
    if mode not in MODES:
        raise ValueError(mode)
    x = encode(rows[:, :3], mode)
    residual = mode in CORRECTIONS
    y = rows[:, 3] - x[:, 0] if residual else rows[:, 3]
    linear, net = learners(
        x,
        y,
        seed,
        deep=mode in ("deep", "deep_delta"),
        steps=900 if mode in RAW else 600,
    )
    if residual:
        linear[0] += 1
    return linear, Predictor(net, mode).eval()


def transferred(models, prior, image):
    if prior.any():
        return [prior] * len(OUTPUTS)
    results = []
    for mode in OUTPUTS:
        mask = prior
        for model in models[mode]:
            if model is not None:
                mask = model.options(image, mask)[-1]
        results.append(mask)
    return results


def learn(views, roots, seed):
    from .data import load_normals
    from .site_cross_section import Section
    from .site_pallor import Pallor

    sources = [r for r in roots if all(v is None for v in views[r, seed])]
    if not sources:
        raise ValueError("Need independent source images for color transfer")
    data = np.vstack([samples(load_normals(r / "train/good")) for r in sources])
    shared = {mode: fit(data, seed, mode) for mode in MODES}
    models = {}
    for root in roots:
        if root in sources:
            continue
        blend, visible = views[root, seed]
        train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
        models[root, seed] = {
            mode: (
                Pallor.learn(blend, train, val, seed, shared=weights),
                Section.learn(visible, train, val, seed, shared=weights),
            )
            for mode, weights in shared.items()
        }
        variants = models[root, seed]
        variants["selected"], hits = select([variants[m] for m in RESIDUALS], val)
        print(root.name, seed, "validation color hits", RESIDUALS, hits, flush=True)
        del train, val
    return models
