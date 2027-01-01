"""Learn missing material from synthetic erasures of healthy silhouettes."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from context_density import project
from context_zoom import ZoomNet


def gray(im):
    return cv.cvtColor(im, cv.COLOR_BGR2GRAY)


def reduce_gray(im):
    return cv.resize(gray(im), None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA)


def discover(stack):
    median = np.median(stack, 0).astype("uint8")
    threshold = cv.threshold(median, 0, 1, cv.THRESH_OTSU)[0]
    stable = (stack.std(0) < 2) & (median <= threshold)
    _, labels = cv.connectedComponents(stable.astype("uint8"))
    border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    outside = np.isin(labels, np.unique(border)) & stable
    inside = median > threshold
    if min(outside.mean(), inside.mean()) < 0.05:
        return None
    upper = np.quantile(stack[:, outside], 0.999)
    lower = np.quantile(stack[:, inside], 0.01)
    if upper >= lower:
        return None
    return float(upper)


def batch(stack, rng, n=12, size=64):
    x = np.zeros((n, 1, size, size), "f")
    y = np.zeros_like(x)
    h, w = stack.shape[1:]
    for i in range(n):
        a, b = rng.integers([h - size + 1, w - size + 1])
        crop = stack[rng.integers(len(stack)), a : a + size, b : b + size].copy()
        if i % 4:
            cut = np.zeros(crop.shape, "uint8")
            center = tuple(rng.integers(10, size - 10, 2))
            axes = tuple(rng.integers(2, 18, 2))
            cv.ellipse(cut, center, axes, float(rng.uniform(0, 180)), 0, 360, 1, -1)
            y[i, 0] = cut * crop
            crop[cut > 0] = 0
        x[i, 0] = crop
    return torch.from_numpy(x), torch.from_numpy(y)


@torch.random.fork_rng(devices=[])
def train(stack, seed, steps=400):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ZoomNet()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(steps):
        x, y = batch(stack, rng)
        z = model(x)
        prob = z.sigmoid()
        loss = F.binary_cross_entropy_with_logits(z, y) - 2 * (prob * y).sum() / (
            prob.sum() + y.sum() + 1
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def proposals(net, silhouette, normal):
    field = net(torch.from_numpy(silhouette.astype("f"))[None, None])[0, 0].numpy()
    for name, signal in [
        ("net", field),
        ("median", normal),
        (
            "closing",
            cv.morphologyEx(
                silhouette.astype("uint8"), cv.MORPH_CLOSE, np.ones((25, 25), "uint8")
            ),
        ),
    ]:
        positive = (signal > 0) & ~silhouette
        n, labels = cv.connectedComponents(positive.astype("uint8"))
        values = np.bincount(
            labels[positive], signal[positive].astype(float), minlength=n
        )
        best = int(values.argmax())
        yield name, float(values[best]), (labels == best) & positive


class GapReview:
    def __init__(self, stack, valid, threshold, seed):
        self.threshold = threshold
        examples = stack > threshold
        self.normal = examples.mean(0) > 0.5
        self.net = train(examples, seed)
        self.limits = {}
        for im in valid:
            for name, v, _ in proposals(self.net, im > threshold, self.normal):
                self.limits[name] = max(v, self.limits.get(name, 0))

    def options(self, image):
        for name, v, mask in proposals(
            self.net, reduce_gray(image) > self.threshold, self.normal
        ):
            if v > self.limits[name]:
                yield name, project(mask, image.shape[:2])
