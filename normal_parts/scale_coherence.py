"""Learn whether position, color and surface texture occur together in good images."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def descriptors(im):
    x = cv.resize(im, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA).astype("f")
    y, u = np.indices(x.shape[:2], dtype="f")
    pos = np.stack([y / len(x), u / x.shape[1]], 2) * np.pi
    fields = [np.cos(pos * k) for k in (1, 2, 4, 8)]
    gray = cv.cvtColor(x, cv.COLOR_BGR2GRAY)
    detail = np.abs(gray - cv.blur(gray, (3, 3)))
    fields.extend([(cv.blur(x, (n, n)) - 128) / 64 for n in (3, 7, 15)])
    for n in (3, 7, 15):
        spread = np.sqrt(
            (cv.blur(gray**2, (n, n)) - cv.blur(gray, (n, n)) ** 2).clip(0)
        )
        fields.extend([np.log1p(spread) - 2, np.log1p(cv.blur(detail, (n, n))) - 2])
    return np.dstack(fields)


def bank(train, seed):
    rng = np.random.default_rng(seed)
    values = []
    for im in train:
        a = descriptors(im)
        values.append(a[tuple(rng.integers(a.shape[:2], size=(2048, 2)).T)])
    return torch.from_numpy(np.concatenate(values))


def perturb(x, mode):
    y = x.clone()
    n = len(x) // 4
    y[:n, 8:] = x[n : 2 * n, 8:]
    if mode == "position":
        y[:, 8:] = x.roll(n, 0)[:, 8:]
        return y
    y[n : 2 * n, 17:] = x[:n, 17:]
    y[2 * n : 3 * n, 8:17] += torch.randn(n, 1) * 0.8
    y[3 * n :, 17:] += torch.randn(len(x) - 3 * n, 1) * 0.9
    return y


def fit(data, seed, mode, steps=1600):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(data.shape[1], 64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            x = data[torch.randint(len(data), (512,))]
            a, b = net(torch.cat([x, perturb(x, mode)])).chunk(2)
            loss = (nn.functional.softplus(a) + nn.functional.softplus(-b)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def field(net, f):
    return net(torch.from_numpy(f)).numpy()[:, :, 0]


def smooth(a):
    return cv.blur(a.clip(0), (15, 15))


def evidence(a, reference):
    diff = (smooth(a) - reference).clip(0)
    _, labels = cv.connectedComponents(np.uint8(a > 0))
    mass = np.bincount(labels.ravel(), weights=a.clip(0).ravel())
    mass[0] = 0
    peak = np.zeros_like(mass)
    np.maximum.at(peak, labels.ravel(), diff.ravel())
    peak[0] = 0
    return labels, {"mass": mass, "peak": peak, "joint": mass * peak}


class Coherence:
    def __init__(self, nets, train, val):
        self.nets = nets
        self.reference = np.max([smooth(self.raw(im)) for im in train], axis=0)
        self.limits = {k: 0.0 for k in ("mass", "peak", "joint")}
        for im in val:
            _, values = evidence(self.raw(im), self.reference)
            for k, v in values.items():
                self.limits[k] = max(self.limits[k], float(v.max()))

    @classmethod
    def learn(cls, train, val, seeds=(42, 7), mode="full"):
        return cls([fit(bank(train, k), k, mode) for k in seeds], train, val)

    def raw(self, im):
        f = descriptors(im)
        return np.mean([field(net, f) for net in self.nets], axis=0)

    def masks(self, im):
        a = self.raw(im)
        labels, values = evidence(a, self.reference)
        out = {}
        for k, v in values.items():
            i = v.argmax()
            if v[i] > self.limits[k]:
                mask = labels == i
                out[k] = cv.resize(mask.astype("f"), im.shape[1::-1]) > 0.5
        return out


def contrast(im):
    x = cv.resize(
        cv.cvtColor(im, cv.COLOR_BGR2GRAY),
        None,
        fx=0.25,
        fy=0.25,
        interpolation=cv.INTER_AREA,
    ).astype("f")
    return np.sqrt((cv.blur(x * x, (15, 15)) - cv.blur(x, (15, 15)) ** 2).clip(0))


def deficit(lower, im):
    diff = (lower - contrast(im)).clip(0) / np.maximum(1, lower)
    _, labels = cv.connectedComponents(np.uint8(diff > 0))
    counts = np.bincount(labels.ravel(), weights=diff.ravel())
    counts[0] = 0
    return counts[labels]


def outline(im, mask):
    # Refit a foreground distribution from confident interior pixels.
    n = 2 * 15 + 1
    region = (
        cv.dilate(np.uint8(mask), cv.getStructuringElement(cv.MORPH_ELLIPSE, (n, n)))
        > 0
    )
    color = cv.blur(im, (5, 5)).astype("f")
    center = np.median(color[mask], axis=0)
    distance = np.linalg.norm(color - center, axis=2)
    accepted = region & (distance <= np.percentile(distance[mask], 95))
    _, labels = cv.connectedComponents(np.uint8(accepted | mask))
    return np.isin(labels, np.unique(labels[mask]))


class VerifiedCoherence(Coherence):
    def __init__(self, nets, train, val):
        super().__init__(nets, train, val)
        self.lower = np.min([contrast(im) for im in train], axis=0)
        self.limits["loss"] = max(float(deficit(self.lower, im).max()) for im in val)

    def masks(self, im):
        out = super().masks(im)
        loss = deficit(self.lower, im)
        best = loss > self.limits["loss"]
        if best.any():
            region = (
                cv.resize(
                    best.astype("uint8"),
                    im.shape[1::-1],
                    interpolation=cv.INTER_NEAREST,
                )
                > 0
            )
            out["loss"] = region
            if "joint" in out and (region & out["joint"]).any():
                out["confirmed"] = out["joint"]
                out["extended"] = outline(im, out["joint"])
                out["union"] = out["joint"] | region
                if (region & out["joint"]).sum() > out["joint"].sum() / 2:
                    out["supported"] = out["extended"]
        return out


class CoherenceInspector:
    """Add a region only when earlier stages were silent and both checks agree."""

    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @property
    def route(self):
        return self.prior.route

    @classmethod
    def learn(cls, train, val, seed, *, starts=(42, 7)):
        from .companion import CompanionInspector

        return cls(
            CompanionInspector.learn(train, val, seed),
            VerifiedCoherence.learn(train, val, starts),
        )

    def predict(self, im):
        old = self.prior.predict(im)
        if old.any():
            return old
        return self.model.masks(im).get("supported", old)
