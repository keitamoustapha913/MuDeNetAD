"""Find unusual narrow highlights by learning from normal surface profiles."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def peaks(im):
    x = cv.GaussianBlur(cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f"), (5, 5), 0.85)
    # Opposite neighbors should both be darker than a ridge.
    offsets = np.array([[4, 0], [0, 4], [3, 3], [3, -3]])
    g = np.stack(
        [
            x - np.maximum(np.roll(x, (i, j), (0, 1)), np.roll(x, (-i, -j), (0, 1)))
            for i, j in offsets
        ]
    )
    a = g.max(0)
    y, u = np.where((a > 4) & (a == cv.dilate(a, np.ones((3, 3), "uint8"))))
    use = (y >= 9) & (u >= 9) & (y < len(im) - 9) & (u < im.shape[1] - 9)
    pts = np.column_stack([y[use], u[use]])
    return pts, offsets[g[:, pts[:, 0], pts[:, 1]].argmax(0)] / 4


def sample(im, pts, directions):
    delta = np.arange(-8, 9)[None, :, None] * directions[:, None, :]
    y, x = (pts[:, None] + np.rint(delta).astype(int)).transpose(2, 0, 1)
    return cv.blur(im, (3, 3))[y, x].astype("f")


def features(a):
    mean = a.mean(1, keepdims=True)
    return np.concatenate(
        [(mean[:, 0] - 128) / 64, ((a - mean) / 16).reshape(len(a), 51)], 1
    )


def simulate(x, rng):
    s = rng.uniform(0.8, 2.7, (len(x), 1))
    u = np.arange(-8, 9)[None] + rng.uniform(-0.7, 0.7, (len(x), 1))
    alpha = np.exp(-0.5 * (u / s) ** 2)
    shift = rng.uniform(12, 65, (len(x), 1)) + rng.normal(0, 3, (len(x), 3))
    return np.float32((x + shift[:, None] * alpha[:, :, None]).clip(0, 255))


def examples(train, seed):
    rng = np.random.default_rng(seed)
    clean = []
    edited = []
    for im in train:
        pts, v = peaks(im)
        if len(pts):
            sel = rng.integers(len(pts), size=384)
            clean.append(sample(im, pts[sel], v[sel]))
        loc = rng.integers([9, 9], np.array(im.shape[:2]) - 9, (256, 2))
        angle = rng.uniform(0, np.pi, len(loc))
        raw = sample(im, loc, np.column_stack([np.cos(angle), np.sin(angle)]))
        edited.append(simulate(raw, rng))
    if not clean:
        return None
    return [torch.from_numpy(features(np.concatenate(a))) for a in [clean, edited]]


def fit(data, seed):
    clean, edited = data
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(54, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(1200):
            x = torch.cat(
                [
                    clean[torch.randint(len(clean), (512,))],
                    edited[torch.randint(len(edited), (128,))],
                ]
            )
            z = net(x).flatten()
            loss = (
                nn.functional.softplus(z[:512]).topk(128).values.mean()
                + nn.functional.softplus(-z[512:]).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


def persistence(im, pts, v):
    # Compare each profile to parallel profiles along the putative ridge.
    g = cv.GaussianBlur(cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f"), (5, 5), 0.85)
    perp = v[:, ::-1] * [1, -1]
    d = np.arange(-6, 7)
    coords = pts[:, None, None] + np.rint(
        perp[:, None, None] * d[None, :, None, None]
        + v[:, None, None] * d[None, None, :, None]
    ).astype(int)
    y, u = coords.transpose(3, 0, 1, 2)
    strip = g[y, u]
    ridge = strip[:, :, 4:9].max(2) - np.maximum(
        strip[:, :, :3].mean(2), strip[:, :, -3:].mean(2)
    )
    return np.percentile(ridge, 25, axis=1).clip(0)


@torch.no_grad()
def votes(im, nets):
    pts, v = peaks(im)
    f = torch.from_numpy(features(sample(im, pts, v)))
    z = np.stack([m(f).numpy().ravel() for m in nets])
    ids = z.max(0) > 0
    pts, v, z = pts[ids], v[ids], z[:, ids]
    evidence = np.zeros((len(nets), *im.shape[:2]), "f")
    raw = np.zeros(im.shape[:2], "f")
    if len(pts):
        y, x = pts.T
        evidence[:, y, x] = z.clip(0) * persistence(im, pts, v)
        raw[y, x] = z.mean(0).clip(0)
    return {
        "raw": raw,
        "first": evidence[0],
        "second": evidence[1],
        "average": evidence.mean(0),
        "shared": evidence.min(0),
    }


def sums(a):
    return cv.boxFilter(a, -1, (41, 41), normalize=False, borderType=cv.BORDER_CONSTANT)


def regions(im, a, *, controls=True):
    integral = sums(a)
    center = np.array(np.unravel_index(integral.argmax(), a.shape))
    pts = np.argwhere(a > 0)
    pts = pts[(np.abs(pts - center) <= 20).all(1)]
    weights = a[tuple(pts.T)]
    origin = np.average(pts, axis=0, weights=weights)
    offsets = pts - origin
    cov = (offsets.T * weights) @ offsets / weights.sum()
    eig, axes = np.linalg.eigh(cov)
    y, x = np.indices(a.shape, dtype="f")
    u, v = axes.T @ np.stack([y.ravel() - origin[0], x.ravel() - origin[1]])
    u, v = u.reshape(a.shape), v.reshape(a.shape)
    near = (np.abs(u) <= 20) & (np.abs(v) <= 20)
    box = (np.abs(u) <= 48) & (np.abs(v) <= 80)
    color = cv.blur(im, (5, 5)).astype("f")
    # Compare chromatic differences separately from luminance.
    pixels = color[near]
    mu = np.median(pixels, axis=0)
    diff = color - mu
    distance = np.linalg.norm(diff - diff.mean(2, keepdims=True), axis=2)
    similar = (distance < 16) & (abs(diff.mean(2)) < 45)
    _, labels = cv.connectedComponents(np.uint8(similar & box))
    ids = np.unique(labels[near & similar])
    body = np.isin(labels, ids[ids > 0])
    out = {"near": near, "body": body}
    if not controls:
        return out
    # Limit broad extrapolation to low contrast surfaces around the reflection.
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)[near]
    lo, mid, hi = np.percentile(gray, [10, 50, 90])
    if hi - lo < mid / 2:
        out["soft"] = body
    if eig[-1] > 4 and eig[0] < eig[-1] / 9 and body.sum() > near.sum():
        out["line"] = body
    return out


class Luster:
    def __init__(self, nets, val):
        self.nets = nets
        self.limits = {}
        for im in val:
            for name, a in votes(im, nets).items():
                self.limits[name] = max(
                    self.limits.get(name, 0.0), float(sums(a).max())
                )

    @classmethod
    def learn(cls, train, val, seeds=(42, 7)):
        if len(seeds) != 2 or seeds[0] == seeds[1]:
            raise ValueError("Two distinct starts are required")
        nets = []
        for s in seeds:
            data = examples(train, s)
            if data is None:
                return None
            nets.append(fit(data, s))
        return cls(nets, val)

    def masks(self, im):
        fields = votes(im, self.nets)
        out = {}
        for name, a in fields.items():
            if sums(a).max() > self.limits[name]:
                options = regions(im, a)
                out[name] = options["near"]
                if name == "average":
                    out.update(options)
        return out


class LusterInspector:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed, *, starts=(42, 7)):
        from .scale_coherence import CoherenceInspector

        return cls(
            CoherenceInspector.learn(train, val, seed), Luster.learn(train, val, starts)
        )

    def predict(self, im):
        previous = self.prior.predict(im)
        if previous.any() or self.model is None:
            return previous
        return self.model.masks(im).get("soft", previous)
