"""Combine frozen 24-cell context with local appearance at 192 cells per side."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def reduce_image(im):
    return cv.resize(im, (192, 192), interpolation=cv.INTER_AREA)


def modify(im, rng, copy):
    h, w = im.shape[:2]
    center = tuple(map(int, rng.uniform(0.1, 0.9, 2) * [w, h]))
    axes = tuple(map(int, rng.uniform(0.012, 0.14, 2) * [w, h]))
    alpha = cv.ellipse(
        np.zeros((h, w), np.uint8),
        center,
        axes,
        float(rng.uniform(0, 180)),
        0,
        360,
        255,
        -1,
    )
    if copy:
        patch = np.roll(im, (int(h * 0.4), int(w * 0.4)), axis=(0, 1))
    else:
        delta = rng.normal(0, 30, 3) + rng.normal(0, 25)
        patch = (im + delta).clip(0, 255).astype(np.uint8)
    x = np.where(alpha[:, :, None] > 0, patch, im)
    return x, reduce_image(alpha) > 127


def details(im):
    x = im.astype("f")
    gray = cv.cvtColor(x, cv.COLOR_BGR2GRAY)
    u, v, w = cv.split(x)
    a = [gray, u - v, w - v]
    for width in (3, 11):
        smooth = cv.blur(gray, (width, width))
        a.extend(
            [
                gray - smooth,
                np.sqrt(
                    np.maximum(
                        0, cv.blur(gray * gray, (width, width)) - smooth * smooth
                    )
                ),
            ]
        )
    return np.stack(a, axis=2)


class Detail:
    def __init__(self, ims):
        ref = np.stack([details(im) for im in ims])
        self.mean = ref.mean(0)
        self.std = ref.std(0).clip(3)

    def inputs(self, im, context):
        z = (details(im) - self.mean) / self.std
        e = np.log1p(z * z)
        fine = np.concatenate([e, cv.blur(e, (5, 5)), cv.blur(e, (15, 15))], axis=2)
        c = cv.resize(context.log().numpy(), (192, 192), interpolation=cv.INTER_LINEAR)
        return torch.from_numpy(np.dstack([fine, c, c - c.max()]))


def fit(detail, images, truth, context, seed, *, sample_indices=None):
    rng = np.random.default_rng(seed)
    xs = []
    ys = []
    for im, mask, c in zip(images, truth, context):
        x = detail.inputs(im, c).reshape(-1, 23)
        if sample_indices is None:
            idx = np.concatenate(
                [
                    rng.choice(np.flatnonzero(mask), 256),
                    rng.choice(np.flatnonzero(~mask), 768),
                ]
            )
        else:
            idx = sample_indices(mask, x, rng)
        xs.append(x[idx])
        ys.append(mask.ravel()[idx])
    data = torch.cat(xs)
    y = torch.from_numpy(np.concatenate(ys)).float()
    models = {}
    for name in ("detail", "joint") if sample_indices is None else ("joint",):
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(23, 24), nn.SiLU(), nn.Linear(24, 1))
            opt = torch.optim.Adam(net.parameters(), lr=0.004)
            x = data.clone()
            if name == "detail":
                x[:, -2:] = 0
            for _ in range(320):
                idx = torch.randint(len(x), (1024,))
                logits = net(x[idx]).flatten()
                loss = nn.functional.binary_cross_entropy_with_logits(logits, y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            models[name] = net
    return models


@torch.no_grad()
def predict(detail, models, image, context):
    x = detail.inputs(image, context)
    joint = models["joint"](x).squeeze(-1)
    x[:, :, -2:] = 0
    local = models["detail"](x).squeeze(-1)
    return torch.stack([local, joint])
