"""Learn the appearance of repeated sections inside a discovered support."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .endpoint_surface import Pattern, patch
from .linked import basis, rectangle
from .shared_span import Span


def samples(p, view):
    return np.stack(
        [
            cv.resize(view[a:b, u:v], (24, 12), interpolation=cv.INTER_AREA)
            for u, a, v, b in p.regions
        ]
    )


def fit(bank, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(3, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 16, 3, 2, 1),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d((2, 3)),
        nn.Flatten(),
        nn.Linear(96, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    bank = tensor(bank)
    for _ in range(260):
        x = bank[torch.randint(len(bank), (48,))]
        altered = x[:24]
        alpha = torch.rand(24, 1, 1, 1) * 0.55
        gray = altered.mean(1, keepdim=True)
        changed = torch.lerp(gray, altered, alpha)
        changed[::2] = altered[::2].flip(-1)
        z = torch.cat([changed, x[24:]])
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(z + 0.03 * torch.randn_like(z))[:, 0], (torch.arange(48) < 24).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def tensor(x):
    return torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255


class Section:
    @classmethod
    @torch.random.fork_rng(devices=[])
    def learn(cls, train, valid, seed, span=None):
        self = cls()
        self.span = span or Span.learn(train, valid, seed)
        if self.span is None:
            return None
        rows = [
            (b, patch(im, b, i))
            for im in np.rot90(train, self.span.turn, axes=(1, 2))
            for i, b in enumerate(self.span.detect(im))
        ]
        dims = np.stack([b[2:4] for b, _ in rows])
        self.width = np.median(dims[:, 0])
        h = np.sort(dims[:, 1])
        self.heights = np.array(
            [
                np.median(g)
                for g in np.split(h, np.flatnonzero(np.diff(h) > self.span.thick) + 1)
            ]
        )
        self.patterns = []
        bank = []
        for j in range(len(self.heights)):
            views = [x for b, x in rows if self.group(b) == j]
            p = Pattern.learn(views)
            if p is None or len(p.regions) < 2:
                return None
            self.patterns.append(p)
            bank.extend(samples(p, x) for x in views)
        self.net = fit(np.concatenate(bank), seed)
        obs = [r for im in valid for r in self.observe(im)]
        if not obs:
            return None
        self.limit = min(r[2].min() for r in obs)
        self.cut = max(0, max(r[3].max() for r in obs))
        self.gap = min(r[4] for r in obs)
        return self

    def group(self, b):
        return np.argmin(abs(b[3] - self.heights))

    @torch.no_grad()
    def observe(self, image):
        im = np.rot90(image, self.span.turn)
        boxes = self.span.detect(im)
        if len(boxes) != 2:
            return
        for i, b in enumerate(boxes):
            if b[2] < self.width - self.span.thick:
                b[:2] += basis(b)[0] * (1 - 2 * i) * (self.width - b[2]) / 2
                b[2] = self.width
            p = self.patterns[self.group(b)]
            x = patch(im, b, i)
            yield (
                b,
                p,
                p.strength(x),
                self.net(tensor(samples(p, x)))[:, 0].numpy(),
                p.continuity(x),
            )

    def options(self, image):
        out = {}
        for i, (b, p, s, z, gap) in enumerate(self.observe(image)):
            for mode, lost in [
                ("net", z > self.cut),
                ("color", s < self.limit * 0.7),
                ("joint", (z > self.cut) & (s < self.limit * 0.7)),
            ]:
                if not lost.any() and gap >= self.gap * 0.7:
                    continue
                m = np.zeros(np.rot90(image, self.span.turn).shape[:2], "B")
                if not lost.any() or lost.all():
                    kind = "split" if not lost.any() else "full"
                    box = b.copy()
                    box[2:4] -= self.span.thick * np.array([0.5, 1.0])
                    rectangle(m, box, 1)
                else:
                    kind = "part"
                    p.mark(m, b, i, lost)
                key = mode + kind
                score = float(max(0, 1 - s.min()))
                mask = np.rot90(m, -self.span.turn) > 0
                if key in out:
                    old, prior = out[key]
                    score = max(score, old)
                    mask |= prior
                out[key] = score, mask
        yield from out.items()


def select(prior, options, method="net", guard=True):
    for kind in ("full", "part", "split"):
        key = method + kind
        if key not in options:
            continue
        if guard and kind == "part" and 0 < 2 * prior < options[key][1]:
            continue
        return key
    return None


class SectionReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_line import LineReview

        prior = LineReview.learn(train, valid, seed)
        if prior.model is None:
            return cls(prior, None)
        return cls(prior, Section.learn(train, valid, seed, prior.model.span))

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None:
            return prior
        options = dict(self.model.options(image))
        key = select(prior.sum(), {k: (s, m.sum()) for k, (s, m) in options.items()})
        return prior if key is None else options[key][1]
