"""Predict support size and attachment margins from the other end or the link."""

import numpy as np
import torch
from torch import nn

from .bridge import box_at


def describe(boxes, measurement):
    _, points, color = measurement
    heights = np.array([b[3] for b in boxes])
    offsets = points - np.array([b[1] for b in boxes]) - heights / 2
    return np.array([*heights, *offsets, *color])


def features(rows, partner):
    n = len(rows)
    heights = rows[:, :2]
    offsets = rows[:, 2:4]
    target = np.stack([heights, heights / 2 + offsets, heights / 2 - offsets], 2)
    if partner:
        x = np.stack([heights[:, ::-1], offsets[:, ::-1]], 2)
    else:
        x = np.repeat(rows[:, None, 4:], 2, axis=1)
    side = np.broadcast_to(np.array([-1.0, 1.0])[None, :, None], (n, 2, 1))
    return np.concatenate([x, side], 2).astype("f"), target.astype("f")


@torch.random.fork_rng(devices=[])
def fit(rows, seed, *, partner, steps=600):
    torch.manual_seed(seed)
    x, y = map(torch.from_numpy, features(rows, partner))
    mu = x.mean((0, 1))
    scale = x.std((0, 1)).clamp_min(1)
    x = (x - mu) / scale
    unit = y[:, :, 0].mean()
    y = y / unit
    net = nn.Sequential(
        nn.Linear(x.shape[-1], 32),
        nn.SiLU(),
        nn.Linear(32, 32),
        nn.SiLU(),
        nn.Linear(32, 5),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.008)
    q = torch.tensor([0.1, 0.1, 0.9, 0.9])
    for _ in range(steps):
        ids = torch.randint(len(x), (64,))
        pred = net(x[ids])
        err = y[ids, :, 1:].repeat(1, 1, 2) - pred[:, :, 1:]
        loss = (
            nn.functional.smooth_l1_loss(pred[:, :, 0], y[ids, :, 0], beta=0.03)
            + torch.maximum(q * err, (q - 1) * err).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), mu, scale, unit, partner


@torch.no_grad()
def predict(model, rows):
    net, mu, scale, unit, partner = model
    x, _ = features(rows, partner)
    return (unit * net((torch.from_numpy(x) - mu) / scale)).numpy()


def outline(bridge, image_shape, boxes, measurement, prediction, *, bounded=True):
    mask, points, _ = measurement
    out = np.zeros(image_shape, "B")
    left = boxes[0][0] + boxes[0][2]
    right = boxes[1][0]
    out[:, left:right] = mask
    for i, (_, y, _, h) in enumerate(boxes):
        delta = prediction[i, 0] - h
        margins = np.array([points[i] - y, y + h - points[i]])
        reach = np.full(2, abs(delta))
        if bounded:
            feasible = (
                prediction[i, 3:] - margins
                if delta > 0
                else margins - prediction[i, 1:3]
            )
            reach = np.clip(feasible, 0, abs(delta))
        x = left - bridge.depth / 2 if i == 0 else right + bridge.depth / 2
        for sign, d in zip((-1, 1), reach, strict=True):
            if d > bridge.width / 2:
                cy = y + h / 2 + sign * (h + np.sign(delta) * d) / 2
                box_at(out, x, cy, bridge.depth, d + bridge.width / 2)
    return out.astype(bool)


def collect(bridge, images):
    from .bridge import ends, measure

    rows = []
    for image in images:
        im = bridge.orient(image)
        boxes = ends(im, bridge.cut, bridge.response)
        if len(boxes) != 2:
            continue
        result = measure(im, boxes, bridge.cut, bridge.response)
        if result is not None and result[1] is not None:
            rows.append(describe(boxes, result))
    return np.array(rows)


class SupportPrediction:
    def __init__(self, models, *, bounded=True):
        self.models = models
        self.bounded = bounded

    @classmethod
    def learn(cls, bridge, train, validation, seed):
        a = collect(bridge, train)
        v = collect(bridge, validation)
        if len(a) < 8 or not len(v):
            return None
        models = []
        for partner in (False, True):
            net = fit(a, seed, partner=partner)
            healthy = np.concatenate([a, v])
            error = abs(predict(net, healthy)[:, :, 0] - healthy[:, :2])
            # Allow one pixel of measurement error at each boundary.
            models.append((net, float(error.max()) + 2))
        return cls(models)

    def options(self, bridge, shape, boxes, measurement):
        row = describe(boxes, measurement)[None]
        for net, threshold in reversed(self.models):
            estimate = predict(net, row)[0]
            if abs(estimate[:, 0] - row[0, :2]).max() > threshold:
                return outline(
                    bridge, shape, boxes, measurement, estimate, bounded=self.bounded
                )
        return None

    def refine(self, bridge, image, prior):
        """Refine only size alarms left untouched by the intervening checks."""
        if not prior.any():
            return prior
        original = bridge.options(image).get("type")
        if original is None or not np.array_equal(prior, original):
            return prior
        return bridge.options(image, support_model=self).get("type", prior)
