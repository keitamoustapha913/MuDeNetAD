"""Learn extended changes in surface appearance on normal component crops."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .site_bruise import crops, project, surface
from .site_crowd import locate
from .site_manifold import Crowd, choose


def surface_inputs(c):
    z = cv.cvtColor(c, cv.COLOR_BGR2YCrCb).astype("f")
    a = cv.resize(z, (48, 48), interpolation=cv.INTER_AREA)
    return np.dstack(
        [(a - 128) / 65, *[(a - cv.blur(a, (w, w))) / 12 for w in (5, 15, 31)]]
    )


fy, fx = np.mgrid[-47.5:48, -47.5:48].astype("f")


def overlay(c, rng):
    theta = rng.uniform(-np.pi, np.pi)
    u = fx * np.cos(theta) + fy * np.sin(theta)
    v = fy * np.cos(theta) - fx * np.sin(theta)
    middle = rng.uniform(-21, 21) + rng.uniform(-0.006, 0.006) * v * v
    distance = np.abs(u - middle)
    width = rng.uniform(6, 23)
    alpha = np.float32(distance < width)
    strength = rng.uniform(0.09, 0.36)
    light = rng.uniform(110, 235)
    out = c + strength * cv.GaussianBlur(alpha, (5, 5), rng.uniform(0.4, 1.3))[
        ..., None
    ] * (light - c.astype("f"))
    return out.clip(0, 255).astype("B"), cv.resize(
        alpha, (48, 48), interpolation=cv.INTER_AREA
    )


def filmnet():
    blocks = []
    for idx, d in enumerate([1, 1, 2, 4, 8, 4, 2, 1]):
        blocks.extend(
            [
                nn.Conv2d(
                    12 if idx == 0 else 8, 8, 3, dilation=d, padding=d, bias=False
                ),
                nn.BatchNorm2d(8),
                nn.SiLU(),
            ]
        )
    return nn.Sequential(*blocks, nn.Conv2d(8, 1, 1)).to(
        memory_format=torch.channels_last
    )


def film_train(cubes, seed, steps=550):
    with torch.random.fork_rng(devices=[]):
        return _fit(cubes, seed, steps)


def _fit(cubes, seed, steps):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = filmnet()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    bank = cubes.reshape(-1, 96, 96, 3)
    for _ in range(steps):
        rows = [
            overlay(c, rng) if j % 3 else (c, np.zeros((48, 48), "f"))
            for j, c in enumerate(bank[rng.integers(len(bank), size=9)])
        ]
        x = torch.from_numpy(np.stack([surface_inputs(c) for c, m in rows])).permute(
            0, 3, 1, 2
        )
        y = torch.from_numpy(np.stack([m for c, m in rows]))
        f = net(x)[:, 0]
        loss = F.binary_cross_entropy_with_logits(f, y, pos_weight=torch.tensor(2.0))
        opt.zero_grad()
        loss.backward()
        opt.step()

    return net.eval()


@torch.no_grad()
def film_scores(net, cubes):
    x = torch.from_numpy(
        np.stack([surface_inputs(c) for c in cubes.reshape(-1, 96, 96, 3)])
    ).permute(0, 3, 1, 2)
    return torch.cat([net(v)[:, 0] for v in x.split(16)]).numpy()


SEEDS = (42, 7, 13, 31)


def views(model, ims):
    pts = locate(model.detector, ims)
    return pts, np.stack(
        [crops(im, p, model.radius) for im, p in zip(ims, pts, strict=True)]
    )


def variants(fields):
    return {
        **{str(k): v for k, v in fields.items()},
        "mean": (fields[42] + fields[7]) * 0.5,
        "repeat": (fields[13] + fields[31]) * 0.5,
    }


def mass(f):
    return np.maximum(f, 0).sum(axis=(-2, -1))


def calibrate(train, val, train_points, val_points):
    floor = val_points[:, :-1, 2].min()
    trusted = train_points[:, :-1, 2].ravel() >= floor
    a, b = variants(train), variants(val)
    limits = {k: max(mass(v).max(), mass(b[k]).max()) for k, v in a.items()}
    limits["filtered"] = max(
        mass(a["mean"])[trusted].max(initial=0), mass(b["mean"]).max()
    )
    limits["validation"] = mass(b["mean"]).max()
    limits["peak"] = max(
        surface(z).max() for z in np.concatenate([a["mean"], b["mean"]])
    )
    return float(floor), limits


def synthetic_limit(nets, validation, healthy_limit):
    """Require evidence comparable to simulated overlays on held-out healthy crops."""
    rng = np.random.default_rng(42)
    altered = np.stack([overlay(c, rng)[0] for c in validation.reshape(-1, 96, 96, 3)])
    field = (film_scores(nets[42], altered) + film_scores(nets[7], altered)) * 0.5
    return max(healthy_limit, float(np.percentile(mass(field), 10)))


def paired_limit(nets, b, training, validation, tp, floor):
    trusted = tp[:, :-1, 2].ravel() >= floor
    healthy = max(
        mass(variants(training)["repeat"])[trusted].max(initial=0),
        mass(variants(validation)["repeat"]).max(),
    )
    return synthetic_limit({42: nets[13], 7: nets[31]}, b, healthy)


def proposals(fields, points, radius, shape, floor, limits):
    groups = variants(fields)
    out = {}
    for name, limit in limits.items():
        fs = groups.get(name, groups["mean"])
        mask = np.zeros(shape, bool)
        for f, p in zip(fs, points[:-1], strict=True):
            if p[2] < floor:
                continue
            strength = surface(f).max() if name == "peak" else mass(f)
            if strength > limit:
                mask |= project(f, p, radius, shape)
        if mask.any():
            out[name] = mask
    return out


@dataclass
class Film:
    model: object
    nets: dict
    floor: float
    limits: dict
    locations: object = None
    repeat_limit: float = 0

    @classmethod
    def learn(cls, train, val):
        models = {s: Crowd.learn(train, val, s) for s in (42, 7)}
        best, _ = choose(models, val)
        return None if best is None else cls.fit(models[best], train, val)

    @classmethod
    def fit(cls, model, train, val):
        tp, a = views(model, train)
        vp, b = views(model, val)
        nets = {s: film_train(a, s) for s in SEEDS}
        training = {s: film_scores(net, a) for s, net in nets.items()}
        validation = {s: film_scores(net, b) for s, net in nets.items()}
        floor, limits = calibrate(training, validation, tp, vp)
        repeat_limit = paired_limit(nets, b, training, validation, tp, floor)
        limits["synthetic"] = synthetic_limit(nets, b, limits["filtered"])
        return cls(model, nets, floor, limits, Locations.fit(tp, vp), repeat_limit)

    def methods(self):
        return self.limits.keys()

    def options(self, im):
        points, cubes = views(self.model, [im])
        return proposals(
            {s: film_scores(net, cubes) for s, net in self.nets.items()},
            points[0],
            self.model.radius,
            im.shape[:2],
            self.floor,
            self.limits,
        )

    def spatial_options(self, fields, points, shape):
        if self.locations is None:
            return {}
        limits = {**self.limits, "repeat_synthetic": self.repeat_limit}
        return self.locations.options(fields, points, self.model.radius, shape, limits)

    def refine(self, im, previous):
        if self.locations is None:
            return previous
        points, cubes = views(self.model, [im])
        fields = {s: film_scores(net, cubes) for s, net in self.nets.items()}
        candidate = self.spatial_options(fields, points[0], im.shape[:2]).get(
            "position"
        )
        return (
            candidate
            if candidate is not None and candidate.sum() > previous.sum()
            else previous
        )


@dataclass
class Locations:
    """Learn plausible center locations from reliable landmarks on healthy photos."""

    tree: object
    limit: float

    @classmethod
    def fit(cls, train, val):
        from scipy.spatial import cKDTree

        candidates = train[:, :-1].reshape(-1, 3)
        xy = candidates[candidates[:, 2] >= val[:, :-1, 2].min(), :2]
        if not len(xy):
            return None
        tree = cKDTree(xy)
        distances = tree.query(val[:, :-1, :2].reshape(-1, 2))[0]
        return cls(tree, float(distances.max()))

    def accepts(self, points):
        return self.tree.query(points[:, :2])[0] <= self.limit

    def options(self, fields, points, radius, shape, limits):
        out = {}
        specs = [
            ("position", (42, 7), "synthetic"),
            ("position_repeat", (13, 31), "repeat"),
        ]
        if "repeat_synthetic" in limits:
            specs.append(("matched", (13, 31), "repeat_synthetic"))
        for tag, pair, mode in specs:
            fs = (fields[pair[0]] + fields[pair[1]]) * 0.5
            keep = self.accepts(points[:-1])
            hit = mass(fs) > limits[mode]
            for name, accepted in [(tag, hit & keep), (tag + "_open", hit)]:
                if not accepted.any():
                    continue
                mask = np.zeros(shape, bool)
                for f, p in zip(fs[accepted], points[:-1][accepted], strict=True):
                    mask |= project(f, p, radius, shape)
                if mask.any():
                    out[name] = mask
        return out
