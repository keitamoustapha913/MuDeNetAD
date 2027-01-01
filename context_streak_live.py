"""Insert bands before detecting edges so training includes alignment errors."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from context_streak import features, observe, outline


def render(im, rng):
    h, w = im.shape[:2]
    canvas = im.copy()
    target = np.zeros((h, w), "f")
    for _ in range(5):
        angle = rng.uniform(0, np.pi)
        along = np.array([np.cos(angle), np.sin(angle)])
        across = np.array([-along[1], along[0]])
        center = rng.uniform(0.1, 0.9, 2) * [w, h]
        radius = rng.uniform(0.06, 0.27) * min(h, w)
        half = rng.uniform(0.004, 0.018) * min(h, w)
        y, x = np.mgrid[-int(half + 2) : int(half + 3), -int(radius) : int(radius) + 1]
        xy = np.rint(center + along * x[..., None] + across * y[..., None]).astype("i")
        # Rasterize with an inverse map to avoid gaps along diagonals.
        x0, y0 = np.maximum(0, xy.min((0, 1)))
        x1, y1 = np.minimum([w, h], xy.max((0, 1)) + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dx, dy = xx - center[0], yy - center[1]
        u, v = dx * along[0] + dy * along[1], dx * across[0] + dy * across[1]
        inside = (np.abs(u) < radius) & (np.abs(v) < half)
        brightness = rng.uniform(20, 225)
        highlight = rng.uniform(-80, 145) * np.exp(
            -(((v / half - rng.uniform(-0.6, 0.6)) / rng.uniform(0.2, 0.8)) ** 2)
        )
        patch = canvas[y0:y1, x0:x1]
        alpha = rng.uniform(0.5, 1)
        patch[inside] = (
            (1 - alpha) * patch[inside] + alpha * (brightness + highlight[inside, None])
        ).clip(0, 255)
        target[y0:y1, x0:x1][inside] = 1
    return cv.GaussianBlur(canvas, (3, 3), 0.65), target


def describe(im, lines, tiles, spatial):
    x = features(torch.from_numpy(tiles))
    if not spatial:
        return x
    h, w = im.shape[:2]
    delta = lines[:, 1] - lines[:, 0]
    lengths = np.linalg.norm(delta, axis=1)
    ux, uy = (delta / lengths[:, None]).T
    geometry = np.column_stack(
        [lines.mean(1) / [w, h], lengths / min(h, w), ux**2 - uy**2, 2 * ux * uy]
    )
    return torch.cat([x, torch.from_numpy(geometry).float()], 1)


def bank(images, spatial=False):
    rng = np.random.default_rng(116)
    neg, positive, labels = [], [], []
    for im in images:
        lines, tiles = observe(im)
        neg.append(describe(im, lines, tiles, spatial))
        lines, tiles, y = observe(*render(im, rng))
        keep = y.max(1) > 0.8
        positive.append(describe(im, lines[keep], tiles[keep], spatial))
        labels.append(y[keep])
    return torch.cat(neg), torch.cat(positive), torch.from_numpy(np.concatenate(labels))


@torch.random.fork_rng(devices=[])
def fit(data, seed):
    torch.manual_seed(seed)
    a, b, c = data
    net = nn.Sequential(
        nn.Linear(a.size(1), 64),
        nn.SiLU(),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Linear(64, 18),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(1100):
        i = torch.randint(len(a), (256,))
        j = torch.randint(len(b), (256,))
        neg, pos = net(torch.cat([a[i], b[j]])).chunk(2)
        loss = (
            F.softplus(neg[:, 0]).mean()
            + F.softplus(-pos[:, 0]).mean()
            + F.binary_cross_entropy_with_logits(pos[:, 1:], c[j])
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


class Rendered:
    spatial = False

    @torch.no_grad()
    def proposals(self, im):
        lines, tiles = observe(im)
        if not len(lines):
            return
        x = describe(im, lines, tiles, self.spatial)
        pred = torch.stack([net(x) for net in self.models]).numpy()
        lengths = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1) / min(im.shape[:2])
        for name, z in [
            ("first", pred[0]),
            ("second", pred[1]),
            ("average", pred.mean(0)),
            ("both", pred.min(0)),
        ]:
            for power in (0, 0.5):
                v = z[:, 0] * lengths**power
                i = int(v.argmax())
                yield name + str(int(2 * power)), float(v[i]), lines[i], z[i, 1:] > 0

    @classmethod
    def learn(cls, train, valid):
        data = bank(train, cls.spatial)
        if min(map(len, data)) == 0:
            return None
        obj = cls()
        obj.models = [fit(data, seed) for seed in (42, 7)]
        obj.limits = {}
        for im in valid:
            for name, v, _, _ in obj.proposals(im):
                obj.limits[name] = max(obj.limits.get(name, 0), v)
        return obj

    def options(self, im):
        for name, v, line, band in self.proposals(im):
            if v > self.limits.get(name, np.inf) and band.any():
                yield name, outline(im.shape[:2], line, band)

    def refine(self, im, prior, method="average1"):
        if prior.any():
            return prior
        return dict(self.options(im)).get(method, prior)


class Spatial(Rendered):
    spatial = True


class Verified:
    """Retain the rendered outline when a healthy-neighbor check flags the photo."""

    def __init__(self, rendered, reference):
        self.rendered = rendered
        self.reference = reference

    @classmethod
    def learn(cls, train, valid):
        """Pass repeatable collections of healthy images, one per split."""
        from context_streak import Streak

        if iter(train) is train or iter(valid) is valid:
            raise ValueError("Both fits need repeatable collections")
        rendered = Rendered.learn(train, valid)
        if rendered is None:
            return None
        reference = Streak.learn(train, valid)
        return None if reference is None else cls(rendered, reference)

    def refine(self, im, prior):
        if prior.any():
            return prior
        proposal = self.rendered.refine(im, prior)
        if proposal.any() and "distance0" in dict(self.reference.options(im)):
            return proposal
        return prior
