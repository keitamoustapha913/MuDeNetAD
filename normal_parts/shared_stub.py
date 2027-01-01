"""Identify shortened parts using inventory, repeated texture and learned ends."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from moving_modes import classify, prepare


def view(im, part, r):
    _, length, _, center, axis, _ = part
    side = np.array([-axis[1], axis[0]])
    y, x = np.mgrid[-r : r + 1, : round(length) + 1]
    grid = (center + (x - length / 2)[..., None] * axis + y[..., None] * side).astype(
        "f"
    )
    return cv.remap(
        cv.cvtColor(im, cv.COLOR_BGR2GRAY), grid, None, cv.INTER_LINEAR
    ).astype("f")


def ends(p, r):
    return (
        np.stack(
            [
                cv.resize(z, (10, 10), interpolation=cv.INTER_AREA)
                for z in [p[:, : 2 * r], p[:, -2 * r :][:, ::-1]]
            ]
        )
        / 128
        - 1
    )


def periodic(p, r):
    w = round(0.35 * r)
    a = p[r - w : r + w + 1, r // 4 : -(r // 4)]
    if a.shape[1] < 4:
        return 0.0
    power = abs(np.fft.rfft(a - a.mean(1, keepdims=True))).mean(0) / a.shape[1]
    return float(power[np.fft.rfftfreq(a.shape[1]) > 1.35 / r].max(initial=0))


@torch.random.fork_rng(devices=[])
def fit(x, seed):
    torch.manual_seed(seed)
    bank = torch.tensor(np.stack(x), dtype=torch.float32)
    net = nn.Sequential(nn.Flatten(), nn.Linear(100, 24), nn.SiLU(), nn.Linear(24, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(300):
        row = bank[torch.randint(len(x), (32,))].flatten(0, 1)
        if torch.rand(()) > 0.5:
            row = row.flip(1)
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(row).ravel(), torch.arange(64).remainder(2).eq(0).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def box(shape, part, start, stop, width):
    _, _, _, center, u, _ = part
    v = u[::-1] * [-1, 1]
    pts = [
        center + a * u + b * v * width / 2
        for a, b in [(start, 1), (start, -1), (stop, -1), (stop, 1)]
    ]
    return cv.fillConvexPoly(np.zeros(shape, "B"), np.rint(pts).astype("i"), 1) > 0


class Stub:
    @classmethod
    def learn(cls, train, valid, seed):
        data = prepare(train)
        if data is None:
            return None
        self = cls()
        self.space, self.centers, self.count, self.widths = data[:4]
        self.r = self.space.radius
        if self.r < 5:
            return None
        examples = []
        self.limit = 0.0
        for images, training in [(train, True), (valid, False)]:
            for im in images:
                parts = self.space.extract(im)[1]
                labels = classify(parts, self.centers, self.r)
                if training:
                    examples.extend(
                        ends(view(im, p, self.r), self.r)
                        for p, k in zip(parts, labels, strict=True)
                        if k
                    )
                for score, *_ in self.short(im, parts):
                    self.limit = max(self.limit, score)
        if not examples or not self.limit:
            return None
        self.net = fit(examples, seed)
        return self

    def short(self, im, parts):
        for part in parts:
            _, length, width, *_ = part
            delta = abs(self.centers - length - 2 * self.r)
            i = delta.argmin()
            if (
                length <= 2 * width
                or delta[i] > 0.65 * self.r
                or width >= 0.85 * self.widths[i]
            ):
                continue
            p = view(im, part, self.r)
            yield periodic(p, self.r), part, i, p

    @torch.no_grad()
    def options(self, im):
        parts = self.space.extract(im)[1]
        labels = classify(parts, self.centers, self.r)
        complete = np.all(
            np.bincount(labels, minlength=len(self.count) + 1)[1:] >= self.count
        )
        top = max(self.short(im, parts), key=lambda a: a[0], default=None)
        if top is None:
            return
        score, part, i, p = top
        ratio = score / self.limit
        if ratio < 0.65:
            return
        a = torch.from_numpy(ends(p, self.r))
        prob = ((self.net(a) + self.net(a.flip(1))) / 2).sigmoid().numpy().ravel()
        half = part[1] / 2
        gap = self.centers[i] - part[1]
        shape = im.shape[:2]
        options = {
            "head": box(shape, part, -half - gap, -half, self.widths[i] * 1.4),
            "tip": box(shape, part, half, half + gap, self.widths[i] * 0.75),
            "extra": box(shape, part, -half, half, self.r),
        }
        for key, m in options.items():
            yield key, (float(ratio), m)
        k = "extra" if complete else ("tip" if prob[0] > 0.5 else "head")
        yield "learned", (float(ratio), options[k])
        yield "confidence", (float(prob[0]), options[k])


def select(prior, options, method="selected"):
    key = "learned" if method in ("selected", "strict") else method
    if key not in options:
        return None
    score, size = options[key]
    if prior < 0.6 * size and score > (1 if method == "strict" else 0.8):
        return key
    return None


class StubReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_finish import FinishReview

        prior = FinishReview.learn(train, valid, seed)
        return cls(
            prior,
            Stub.learn(train, valid, seed) if prior.model is not None else None,
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None:
            return prior
        options = dict(self.model.options(image))
        key = select(prior.sum(), {k: (s, m.sum()) for k, (s, m) in options.items()})
        if key is None:
            return prior
        return options[key][1]
