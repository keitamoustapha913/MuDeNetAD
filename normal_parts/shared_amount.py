"""Estimate the amount of freely oriented material from local texture."""

import cv2 as cv
import numpy as np
import torch

from . import extent_sets as ext
from . import length_completion as lc
from .mobile_partners import width
from .shared_annulus import accessible, discover, gray, gray_image, margins


def features(im, span):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f") / 255
    a = []
    step = max(1, round(span / 4))

    def pool(x):
        return cv.blur(x, (round(span),) * 2)[::step, ::step]

    a.extend([pool(g), pool(g * g)])
    for sigma in [0, span / 20, span / 10, span / 5]:
        b = cv.GaussianBlur(g, (0, 0), sigma) if sigma else g
        x, y = [cv.Sobel(b, -1, i, 1 - i) for i in [0, 1]]
        u, v, w = pool(x * x), pool(y * y), pool(x * y)
        a.extend([u + v, np.hypot(u - v, 2 * w), pool(abs(cv.Laplacian(b, -1)))])
    return np.stack(a, -1)


def training(ims, rows, sizes, span):
    samples = []
    for im, r in zip(ims, rows, strict=True):
        groups = lc.groups(r, sizes)
        if len(groups) != len(sizes) or len({k for k, _ in groups}) != len(sizes):
            continue
        label = np.zeros(im.shape[:2], "uint8")
        for _, ids in groups:
            w, _h, x, y, t, _ = r[ids[0]]
            cv.fillConvexPoly(
                label,
                np.rint(cv.boxPoints(((x, y), (w, span), np.rad2deg(t)))).astype("i"),
                1,
            )
        step = max(1, round(span / 4))
        samples.append((features(im, span), label[::step, ::step]))
    return (
        [np.stack(s) for s in zip(*samples, strict=True)]
        if len(samples) >= 12
        else None
    )


@torch.random.fork_rng(devices=[])
def netfit(X, Y, seed):
    from torch import nn

    torch.manual_seed(seed)
    x = torch.from_numpy(X.reshape(-1, X.shape[-1]))
    y = torch.from_numpy(Y.ravel()).float()
    mean = x.mean(0)
    std = x.std(0).clamp_min(1e-6)
    x = (x - mean) / std
    net = nn.Sequential(
        nn.Linear(x.shape[1], 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(500):
        ids = torch.randint(len(y), (2048,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[ids]).flatten(), y[ids]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net, mean, std


@torch.no_grad()
def mass(net, f):
    n, m, s = net
    return n((torch.from_numpy(f) - m) / s).sigmoid().sum().item()


class TextureAmount:
    @classmethod
    def learn(cls, train, valid, seed):
        if not len(train) or not len(valid):
            return None
        ims = train[::3]
        rows = [ext.proposals(im) for im in ims]
        sizes = lc.discover_sizes(rows)
        if sizes is None:
            return None
        _, span = width(
            [ext.crops(im, r, min(sizes)) for im, r in zip(ims, rows, strict=True)],
            sizes,
        )
        if not 1 <= span < min(sizes):
            return None
        a = np.stack([gray_image(im) for im in train])
        spec = discover(a[:64])
        if spec is None or spec[0] < 0.6 or spec[1] != 1:
            return None
        margin = margins(a, [gray(im) for im in train], spec, radius_scale=2)
        if margin is None:
            return None
        samples = training(ims, rows, sizes, span)
        if samples is None:
            return None
        net = netfit(*samples, seed)
        limit = min(mass(net, features(im, span)) for im in valid)
        calibration = (len(samples[0]), span, limit)
        return cls(net, margin, calibration)

    def __init__(self, net, margin, info):
        self.net, self.margin = net, margin
        self.examples, self.span, self.limit = info

    def options(self, image):
        if mass(self.net, features(image, self.span)) < self.limit:
            yield "low", accessible(gray(image), self.margin)


class AmountReview:
    def __init__(self, prior, model):
        self.prior, self.model = prior, model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_mate import MateReview

        return cls(
            MateReview.learn(train, valid, seed),
            TextureAmount.learn(train, valid, seed),
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if prior.any() or self.model is None:
            return prior
        return dict(self.model.options(image)).get("low", prior)
