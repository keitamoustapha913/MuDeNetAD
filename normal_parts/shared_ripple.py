"""Find an unfamiliar surface among extra instances of a repeated part."""

import numpy as np
import torch

from .peak_set import discover
from .site_rim_gap import limits
from .site_ring_scale import edgestats, sample


def spectrum(views, bounds):
    lo, hi = bounds
    band = views[..., lo:hi, :]
    return (
        np.abs(np.fft.rfft(band, axis=-1)[..., 1:]).mean(-2).astype("f")
        / band.shape[-1]
    )


def fit(x, seed):
    nn = torch.nn
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        a = torch.from_numpy(x)
        n = a.shape[-1]
        net = nn.Sequential(
            nn.Linear(n, 32),
            nn.SiLU(),
            nn.Linear(32, 6),
            nn.SiLU(),
            nn.Linear(6, 32),
            nn.SiLU(),
            nn.Linear(32, n),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(600):
            y = a[torch.randint(len(a), (64,))]
            loss = (net(y) - y).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def errors(net, x):
    residual = net(torch.from_numpy(x)).numpy() - x
    return np.stack([np.linalg.norm(residual, axis=-1), x.mean(-1)], -1)


def outline(shape, point, view, inside, bounds, radius):
    lo, hi = bounds
    drop = np.clip((view[:-4] - view[4:]) / 35, -1, 1).mean(-1)
    r = np.arange(len(drop)) + 2
    ok = (r > inside + 2) & (r <= hi + (hi - lo) / 2)
    if not ok.any() or drop[ok].max() <= 0:
        return None
    outside = r[ok][drop[ok].argmax()]
    y, x = np.ogrid[: shape[0], : shape[1]]
    dist = np.hypot(x - point[0], y - point[1]) * 10 / radius
    return (dist >= inside) & (dist <= outside)


class Ripple:
    @classmethod
    def learn(cls, train, valid, seed):
        if not len(train) or not len(valid):
            return None
        self = cls()
        pop = self.pop = discover(train[::8])
        if not pop.count or pop.separation <= 1:
            return None

        def views(images):
            return np.stack([sample(im, pop, False)[1][: pop.count] for im in images])

        bank = views(train)
        self.bounds = limits(bank)
        if self.bounds is None:
            return None
        strength, rise = edgestats(bank)
        self.floor = np.percentile(strength, 10)
        self.low, self.high = np.percentile(rise, [1, 99])
        x = spectrum(bank, self.bounds).reshape(-1, 64)
        self.net = fit(x, seed)
        val = spectrum(views(valid), self.bounds).reshape(-1, 64)
        self.limit = errors(self.net, np.vstack([x, val])).max(0).clip(1e-6)
        return self

    def options(self, image):
        peaks, v = sample(image, self.pop, False)
        strength, rise = edgestats(v)
        ok = (
            (peaks[:, 0] >= self.pop.cutoff)
            & (strength >= self.floor)
            & (rise >= self.low)
            & (rise <= self.high)
        )
        if ok.sum() <= self.pop.count:
            return
        scores = errors(self.net, spectrum(v, self.bounds)) / self.limit
        for key, z in zip(("net", "energy"), scores.T, strict=True):
            i = np.argmax(np.where(ok, z, -1))
            mask = outline(
                image.shape[:2],
                peaks[i, 1:],
                v[i],
                rise[i],
                self.bounds,
                self.pop.radius,
            )
            if mask is not None and mask.any():
                yield key, (float(z[i]), mask)


def select(prior, options, method="selected"):
    key = "net" if method == "selected" else method
    if key in options:
        score, size = options[key]
        if prior > size and score > 1:
            return key
    return None


class RippleReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_diameter import DiameterReview

        prior = DiameterReview.learn(train, valid, seed)
        return cls(
            prior,
            Ripple.learn(train, valid, seed) if prior.model is not None else None,
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None or not prior.any():
            return prior
        options = dict(self.model.options(image))
        key = select(prior.sum(), {k: (s, m.sum()) for k, (s, m) in options.items()})
        if key is None:
            return prior
        mask = options[key][1]
        return mask if (mask & prior).sum() > mask.sum() / 2 else prior
