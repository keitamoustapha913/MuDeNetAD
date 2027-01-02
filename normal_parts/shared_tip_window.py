"""Recognize early endings by learning local examples of healthy tips."""

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn

from . import shared_lattice as previous
from . import shared_occupancy_strip as strip
from .shared_repeat_pose import Pose, refine


def signal(z):
    mat = np.lib.stride_tricks.sliding_window_view(z[7:24].astype("f"), 24, axis=1)
    fft = abs(np.fft.rfft((mat - mat.mean(2, keepdims=True)) * np.hanning(24)))
    power = fft[:, :, 5:7].max(2)
    return np.stack(
        [power.mean(0), (power / (np.linalg.norm(fft, axis=2) + 1)).mean(0)], 1
    )


def vector(r, plain=False):
    """Sample five brightness bands and two texture statistics along a part."""
    z = r.pixels
    v = signal(z)
    d = z[8:23].astype("f").reshape(5, 3, -1).mean(1)
    d = d[:, 4 : 4 + len(v)].T
    a = np.c_[d / 100 - 1, v[:, 0] / 100, v[:, 1] * 2].astype("f")
    if plain:
        a[:, 5:] = 0
    # Window j begins at brightness column j+8. The head is at column 16.
    # Label the window by the candidate endpoint j+20 within the strip.
    return (
        np.lib.stride_tricks.sliding_window_view(a, 48, axis=0)
        .reshape(len(v) - 47, 7, 12, 4)
        .mean(3)
        .reshape(len(v) - 47, -1)[4:99]
    )


@torch.random.fork_rng(devices=[])
def train(groups, short, seed, plain=False):
    torch.manual_seed(seed)
    x = []
    y = []
    for g in groups:
        for r in g:
            if r.quality < 0.65:
                continue
            f = vector(r, plain)
            x.append(f[30:62:2])
            y.extend([0] * 16)
            d = strip.features([r])[1][0]
            i = d.argmax() + 50
            if abs(i - short) <= 8 and d.max() > 50 and r.quality > 0.7:
                x.append(f[i - 22 : i - 17])
                y.extend([1] * 5)
    if sum(y) < 40:
        return None
    x = torch.tensor(np.vstack(x))
    y = torch.tensor(y).float()
    net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.SiLU(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(250):
        i = torch.randint(len(y), (128,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[i])[:, 0], y[i], pos_weight=torch.tensor(10.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def score(rows, net, plain):
    found = []
    for r in rows:
        if r.quality < 0.7 or signal(r.pixels)[32:48, 1].mean() < 0.25:
            continue
        z = net(torch.tensor(vector(r, plain))).numpy().ravel()[32:62]
        found.append((float(z.max()), strip.Part(r, int(z.argmax() + 52), 0.0)))
    return found


def straighten(part):
    r = part.strip
    crop = np.pad(r.pixels, ((1, 1), (0, 0)), mode="edge")
    point, axis = refine(Pose(r.quality, r.origin, r.axis, crop), part.end)
    return replace(part, strip=replace(r, origin=point, axis=axis))


def outline(found, limit, ends, shape, *, adjust=False):
    mask = np.zeros(shape, bool)
    parts = [part for value, part in found if value > limit]
    stop = ends[1] if len(parts) > 1 else ends[0]
    if adjust and parts:
        # A visible long companion leaves only the short role unfilled.
        long_present = any(
            value <= limit and signal(p.strip.pixels)[110:130, 1].mean() > 0.25
            for value, p in found
        )
        stop = ends[0] if long_present else ends[1]
        parts = list(map(straighten, parts))
    for part in parts:
        part.paint(mask, part.end, stop, 12)
    return mask


@dataclass
class Tips:
    model: strip.Shortfall
    nets: dict
    limits: dict

    @classmethod
    def learn(cls, model, images, valid, seed):
        # Keep the search through 81 separated from a normal tip by at least 17.
        # The last positive (short + 8 + 2) must fit the last window at 114.
        if (
            model is None
            or not len(valid)
            or not 98 <= model.ends[0] <= 104
            or model.ends[1] > 162
        ):
            return None
        groups = [strip.strips(im, model, threshold=0.05) for im in [*images, *valid]]
        return cls.fit(model, groups, len(images), seed)

    @classmethod
    def fit(cls, model, groups, n, seed):
        nets = {}
        limits = {}
        for plain in (False, True):
            net = train(groups[:n], model.ends[0], seed, plain)
            if net is None:
                return None
            nets[plain] = net
            limits[plain] = max(
                (v for g in groups for v, _ in score(g, net, plain)), default=-np.inf
            )
        return cls(model, nets, limits)

    def decide(self, rows, prior):
        out = dict.fromkeys(("prior", "plain", "calibrated", "initial", "joint"), prior)
        if prior.any():
            return out
        for plain, net in self.nets.items():
            found = score(rows, net, plain)
            limit = self.limits[plain]
            if not plain:
                out["calibrated"] = outline(
                    found, limit, self.model.ends, prior.shape, adjust=True
                )
                out["initial"] = outline(
                    found, max(limit, np.log(99)), self.model.ends, prior.shape
                )
            out["plain" if plain else "joint"] = outline(
                found, max(limit, np.log(99)), self.model.ends, prior.shape, adjust=True
            )
        return out

    def options(self, image, prior):
        return self.decide(
            [] if prior.any() else strip.strips(image, self.model, threshold=0.05),
            prior,
        )


@dataclass
class Inspector:
    base: previous.Inspector
    tips: Tips | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        return cls(base, Tips.learn(strip.find_model(base), images, valid, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return prior if self.tips is None else self.tips.options(image, prior)["joint"]
