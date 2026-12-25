"""Locate context pixels that predict a learned component direction."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .context_views import collect, features, observe


def bins(image):
    b, g, r = np.moveaxis(image, -1, 0)
    return ((b.astype(np.int32) // 8) * 32 + g // 8) * 32 + r // 8


def counts(images, points, radius):
    out = []
    for im, ps in zip(images, points, strict=True):
        q = bins(im)
        for x, y in np.rint(ps).astype(int):
            q[max(0, y - radius) : y + radius, max(0, x - radius) : x + radius] = 32768
        out.append(np.bincount(q.ravel(), minlength=32769)[:-1])
    return np.stack(out)


def table(histograms, directions):
    """One zero-vector pseudo-observation per photo shrinks rare colors."""
    return histograms.T @ directions / (histograms.sum(0)[:, None] + len(histograms))


@dataclass
class Support:
    observations: np.ndarray
    limit: float

    @classmethod
    def learn(cls, train, val):
        return cls(train, float(cdist(val, train).min(1).max()))

    def accepts(self, value):
        return cdist(value[None], self.observations).min() <= self.limit


@dataclass
class CodePixels:
    code: object
    fields: dict
    neural: dict
    supports: dict
    context: Support

    @classmethod
    @torch.no_grad()
    def learn(cls, code, train, val, rows, seed):
        if not code.networks:
            return None
        points = rows["train"][:, :-1, :2]
        p, h = collect(train, points, code.centers, code.radius)
        u, v = collect(val, rows["val"][:, :-1, :2], code.centers, code.radius)
        x, y = features(p), features(u)
        hist = counts(train, points, code.radius)
        fields = {}
        supports = {}
        neural = {}
        for j, (a, _) in code.networks.items():
            z = a(x[:, j]).numpy()
            shuffled = np.random.default_rng(seed).permutation(z)
            neural[j] = {
                name: fit_colors(train, points, code.radius, target, seed)
                for name, target in (("neural", z), ("neural_shuffled", shuffled))
            }
            fields[j] = [
                table(hist, z),
                table(hist, shuffled),
            ]
            supports[j] = Support.learn(x[:, j], y[:, j])
        return cls(code, fields, neural, supports, Support.learn(h, v))

    @torch.no_grad()
    def masks(self, image, row, conflicts):
        points = row[:-1, :2]
        order = linear_sum_assignment(cdist(self.code.centers, points))[1]
        patches, hist = observe(image, points[order], self.code.radius)
        x = features(patches[None])[0]
        ids = bins(image)
        out = {
            k: np.zeros(ids.shape, bool)
            for k in (
                "raw",
                "supported",
                "shuffled",
                "reference",
                "neural",
                "neural_shuffled",
            )
        }
        for j in conflicts:
            a, b = self.code.networks[j]
            direction = b(hist[None]).numpy()[0]
            field, control = self.fields[j]
            actual = (field @ direction)[ids] > 0.5
            out["raw"] |= actual
            if self.supports[j].accepts(x[j]):
                if self.context.accepts(hist):
                    out["supported"] |= actual
                    colors = torch.as_tensor(image).float() / 127.5 - 1
                    for name, model in self.neural[j].items():
                        predictions = model(colors).numpy()
                        out[name] |= (predictions @ direction) > 0.5
                    out["reference"] |= actual
                    out["shuffled"] |= (control @ direction)[ids] > 0.5
                else:
                    out["reference"] |= (field @ a(x[j : j + 1]).numpy()[0])[ids] > 0.5
        return out


def fit_colors(images, points, radius, directions, seed):
    """Regress the patch code on randomly sampled individual outside pixels."""
    rng = np.random.default_rng(seed)
    colors = []
    for image, centers in zip(images, points, strict=True):
        h, w = image.shape[:2]
        y, x = rng.integers(h, size=8192), rng.integers(w, size=8192)
        keep = np.ones(len(x), bool)
        for cx, cy in np.rint(centers).astype(int):
            keep &= ~(
                (x >= cx - radius)
                & (x < cx + radius)
                & (y >= cy - radius)
                & (y < cy + radius)
            )
        if not keep.any():
            raise ValueError("No surrounding pixels")
        ids = rng.choice(np.flatnonzero(keep), 4096)
        colors.append(image[y[ids], x[ids]])
    values = torch.tensor(np.stack(colors)).float() / 127.5 - 1
    targets = torch.as_tensor(directions, dtype=torch.float32)
    with torch.enable_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        nn = torch.nn
        net = nn.Sequential(
            nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 2)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(600):
            ids = torch.randint(len(images), (2048,))
            predictions = net(values[ids, torch.randint(values.shape[1], ids.shape)])
            loss = (predictions - targets[ids]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()
