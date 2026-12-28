"""Recover incomplete texture warnings from noisy healthy silhouettes."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch


def examples(patterns, seed, count=384):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(count):
        p = patterns[i % len(patterns)]
        y, x = np.nonzero(p)
        center = (float(x.mean()), float(y.mean()))
        mat = cv.getRotationMatrix2D(
            center, rng.uniform(0, 360), rng.uniform(0.24, 0.38)
        )
        # The aligned detector samples every other column along the part.
        mat[:, 0] *= 2
        mat[:, 2] = 40 - mat[:, :2] @ center
        target = cv.warpAffine(p, mat, (80, 80), flags=cv.INTER_NEAREST)
        inside = cv.distanceTransform(target, cv.DIST_L2, 5)
        outside = cv.distanceTransform(1 - target, cv.DIST_L2, 5)
        noise = cv.resize(
            rng.standard_normal((10, 10)).astype("f"),
            (80, 80),
            interpolation=cv.INTER_CUBIC,
        )
        noisy = inside - outside + rng.uniform(0.4, 1.3) * noise > rng.uniform(0, 2.8)
        rows.append(np.stack([noisy, target]))
    return torch.tensor(np.stack(rows), dtype=torch.float32)


def fit(patterns, seed):
    data = examples(patterns, seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        nn = torch.nn
        net = nn.Sequential(
            nn.Conv2d(1, 8, 5, padding=2),
            nn.SiLU(),
            nn.Conv2d(8, 12, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(12, 8, 3, padding=3, dilation=3),
            nn.SiLU(),
            nn.Conv2d(8, 1, 3, padding=1),
        )
        net = net.to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.007)
        for _ in range(150):
            batch = data[torch.randint(len(data), (8,))]
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(batch[:, :1]), batch[:, 1:]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def complete(net, m, scale):
    x, y, w, h = cv.boundingRect(m.astype("B"))
    r = round(scale * 2)
    roi = np.s_[max(0, y - r) : y + h + r, max(0, x - r) : x + w + r]
    a = m[roi].astype("f")
    b = cv.resize(a, None, fx=6 / scale, fy=6 / scale, interpolation=cv.INTER_AREA)
    prob = net(torch.from_numpy(b)[None, None]).sigmoid().numpy()[0, 0]
    out = np.zeros(m.shape, "f")
    out[roi] = cv.resize(prob, a.shape[::-1])
    return out


def texture_warning(history):
    return any(
        not history[start].any() and history[finish].any()
        for start, finish in (
            ("surplus_review", "wave_range"),
            ("indent_repair", "debris_either"),
        )
    )


@dataclass
class Completion:
    net: object
    scale: float
    names = ("completion_margin", "completion_neural", "completion_union")

    @classmethod
    def learn(cls, span, seed):
        if span is None:
            return None
        scale = span.dense[3]
        patterns = span.dense[-1]
        if scale < 4 or not len(patterns) or not all(np.any(p) for p in patterns):
            return None
        return cls(fit(patterns, seed), scale)

    def options(self, prior, history):
        unchanged = [prior] * len(self.names)
        if not texture_warning(history) or prior.sum() < 3:
            return unchanged
        # The training silhouettes are elongated. Avoid growing round spots.
        small, large = np.linalg.eigvalsh(np.cov(np.argwhere(prior).T))
        if large < 1.25**2 * small:
            return unchanged
        r = max(1, round(self.scale / 10))
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        margin = cv.dilate(prior.astype("B"), kernel) > 0
        neural = prior | (complete(self.net, prior, self.scale) > 0.35)
        return [margin, neural, margin | neural]
