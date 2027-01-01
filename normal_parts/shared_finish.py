"""Learn normal color and texture along aligned mobile components."""

import cv2 as cv
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

from moving_modes import prepare


@torch.random.fork_rng(devices=[])
def train_net(bank, seed):
    torch.manual_seed(seed)
    x = torch.tensor(bank, dtype=torch.float32)
    n = x.shape[1]
    model = nn.Sequential(
        nn.Linear(n, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1)
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(1200):
        batch = x[torch.randint(len(x), (256,))]
        edited = batch + torch.randn_like(batch) * torch.rand(256, 1) * 2
        pred = model(torch.cat([batch, edited])).ravel()
        loss = nn.functional.softplus(torch.cat([pred[:256], -pred[256:]])).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def features(z, radius):
    mid = len(z) // 2
    half = max(1, round(radius * 0.4))
    p = z[mid - half : mid + half + 1]
    b, g, r = p.mean(0).T
    gray = p.mean(2)
    a = np.stack(
        [
            r,
            r - g,
            r - b,
            gray.std(0),
            abs(np.diff(gray, axis=0)).mean(0),
            abs(np.diff(gray, axis=1, prepend=gray[:, :1])).mean(0),
        ],
        1,
    )
    return cv.blur(a, (1, radius))


def outline(shape, grid, profile, threshold, radius):
    center = profile.argmax()
    left = np.flatnonzero(profile[:center] < threshold)
    right = np.flatnonzero(profile[center:] < threshold)
    pad = radius // 3
    lo = max(0, (left[-1] + 1 if len(left) else 0) - pad)
    hi = min(
        len(profile) - 1,
        (center + right[0] - 1 if len(right) else len(profile) - 1) + pad,
    )
    edge = len(grid) // 2
    w = round(radius * 0.55)
    pts = grid[[edge - w, edge + w, edge + w, edge - w], [lo, lo, hi, hi]]
    return cv.fillConvexPoly(np.zeros(shape, "B"), np.rint(pts).astype("i"), 1) > 0


class Finish:
    def aligned(self, im):
        r = self.space.radius
        for _, length, width, center, axis, _ in self.space.extract(im)[1]:
            if length < 2 * width or abs(self.centers - length).min() > r / 2:
                continue
            side = np.array([-axis[1], axis[0]])
            y, x = np.mgrid[1 - r : r, : round(length)]
            grid = (
                center + (x - length / 2)[..., None] * axis + y[..., None] * side
            ).astype("f")
            p = cv.remap(im, grid, None, cv.INTER_LINEAR).astype("f")
            yield features(p, r), grid

    @classmethod
    def learn(cls, train, valid, seed):
        if not len(train) or not len(valid):
            return None
        data = prepare(train)
        if data is None:
            return None
        self = cls()
        self.space, self.centers = data[:2]
        if self.space.radius < 5:
            return None
        rows = [f[::4] for im in train for f, _ in self.aligned(im)]
        if not rows:
            return None
        bank = np.vstack(rows)
        if len(bank) < 5:
            return None
        self.mu = bank.mean(0)
        self.scale = bank.std(0).clip(0.01)
        x = (bank - self.mu) / self.scale
        self.tree = cKDTree(x)
        self.net = train_net(x, seed)
        peaks = [s.max(0) for im in valid for s, _ in self.profiles(im)]
        if not peaks:
            return None
        self.limit = np.max(peaks, 0).clip(0.01)
        return self

    @torch.no_grad()
    def profiles(self, im):
        for f, grid in self.aligned(im):
            x = (f - self.mu) / self.scale
            d = self.tree.query(x, k=5)[0].mean(1)
            n = self.net(torch.from_numpy(x)).numpy().ravel()
            yield (
                cv.blur(np.stack([d, n], 1), (1, round(self.space.radius * 0.75))),
                grid,
            )

    def options(self, image):
        rows = list(self.profiles(image))
        if not rows:
            return
        for j, key in enumerate(("distance", "net")):
            s, grid = max(rows, key=lambda a: a[0][:, j].max())
            z = s / self.limit
            if z[:, j].max() <= 1:
                continue
            confidence = float(z[:, 0].max())
            for k, threshold in enumerate((0.4, 0.6, 0.8)):
                m = outline(
                    image.shape[:2], grid, z[:, j], threshold, self.space.radius
                )
                if m.any():
                    yield key + str(k), (confidence, m)


def select(prior, options, method="selected"):
    if prior:
        return None
    if method == "selected":
        if "distance0" in options:
            return "distance0"
        if options.get("net0", (0, 0))[0] > 0.7:
            return "net0"
        return None
    return method if method in options else None


class FinishReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_tint import TintReview

        prior = TintReview.learn(train, valid, seed)
        return cls(
            prior,
            Finish.learn(train, valid, seed) if prior.model is not None else None,
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None or prior.any():
            return prior
        options = dict(self.model.options(image))
        key = select(prior.sum(), {k: (s, m.sum()) for k, (s, m) in options.items()})
        if key is None:
            return prior
        return options[key][1]
