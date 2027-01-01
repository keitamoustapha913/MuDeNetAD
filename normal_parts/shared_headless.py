"""Learn which end of a shortened part has lost material."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import shared_arcs as previous
from . import shared_lengths as length_model
from . import shared_roaming as roaming


def proposals(image, model):
    moving = model.model.types.moving
    _, cs = roaming.dense(moving.net, [roaming.thumb(image)], moving.template)
    return length_model.proposals(
        length_model.residual(
            image, cs[0, : moving.count], model.model, model.background, model.area
        )
    )


def candidates(rows, model, depth):
    ret = []
    for r in rows:
        l, w, o, u = r
        if not model.width * 0.45 <= w <= model.width * 0.8:
            continue
        if min(abs(l + model.width - n) for n in model.lengths) > model.width * 0.25:
            continue
        x, y = np.rint(o + u * l * 0.5).astype(int)
        if not (0 <= y < depth.shape[0] and 0 <= x < depth.shape[1]):
            continue
        if depth[y, x] < model.width:
            continue
        ret.append(r)
    return ret


def strip(im, r):
    l, _, o, u = r
    x = np.linspace(0, l, 128)
    v = np.array([-u[1], u[0]])
    coords = o + np.arange(-16, 17)[:, None, None] * v + x[:, None] * u
    return cv.remap(
        cv.cvtColor(im, cv.COLOR_BGR2GRAY), coords.astype("f"), None, cv.INTER_LINEAR
    )


def features(g):
    """Compare brightness, gradients and variation in four longitudinal bands."""
    a = g[8:25, 4:124].astype("f").reshape(17, 4, -1)
    d = np.abs(np.diff(a, axis=2))
    r = a.mean((0, 2))
    return np.r_[r / 128 - 1, d.mean((0, 2)) / 10, a.std(2).mean(0) / 20]


def training_pairs(bank, ims, model, depth):
    """Crop either end of aligned healthy parts and label the missing leading end."""
    x = []
    y = []
    for im, rs in zip(ims, bank):
        for r in candidates(rs, model, depth):
            g = strip(im, r)
            x.extend([features(g), features(g[::-1, ::-1])])
            y.extend([0, 0])
        parts = length_model.members(rs, model.sizes)
        if sorted(j for j, r in parts) != [0, 1]:
            continue
        _, scores = model.matches(cv.cvtColor(im, cv.COLOR_BGR2GRAY), parts)
        for (j, (l, w, o, u)), (v, dx, dy) in zip(parts, scores):
            if v < 0.55:
                continue
            o = o + dx * u + dy * np.array([-u[1], u[0]])
            l = model.lengths[j]
            for shift in [-3, 0, 3]:
                for t in [-2, 0, 2]:
                    org = o + shift * u + t * np.array([-u[1], u[0]])
                    for label, start in [(1, model.width), (0, 0)]:
                        g = strip(im, (l - model.width, w, org + u * start, u))
                        x.extend([features(g), features(g[::-1, ::-1])])
                        y.extend([label, 0])

    if not any(y):
        return None
    return torch.tensor(np.stack(x)), torch.tensor(y).float()


@torch.random.fork_rng(devices=[])
def train(data, seed):
    x, y = data
    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], 32), torch.nn.SiLU(), torch.nn.Linear(32, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(160):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x)[:, 0], y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def logits(net, im, row):
    g = strip(im, row)
    return (
        net(torch.tensor(np.stack([features(g), features(g[::-1, ::-1])])))
        .detach()
        .numpy()
        .ravel()
    )


def project(row, shape, width, reverse=False, wide=0.67):
    l, _, o, u = row
    if reverse:
        o = o + u * l
        u = -u
    q = (
        np.array([[0, -wide], [-1, -wide], [-1, wide], [0, wide]])
        * width
        @ np.stack([u, [-u[1], u[0]]])
        + o
    )
    return cv.fillConvexPoly(np.zeros(shape, "B"), np.rint(q).astype("i"), 1) > 0


def confidence(scores):
    return float(np.ptp(scores)) if scores.max() > 0 else 0.0


@dataclass
class Headless:
    model: length_model.Lengths
    depth: np.ndarray
    net: torch.nn.Module
    samples: int
    limit: float

    @classmethod
    def learn(cls, model, rails, images, valid, seed):
        if model is None or rails is None or not len(valid) or not len(images):
            return None
        bank = [proposals(im, model) for im in images]
        data = training_pairs(bank, images, model, rails.depth)
        if data is None:
            return None
        net = train(data, seed)
        # Require at least fourfold odds between opposing orientations.
        limit = np.log(4.0)
        for im in valid:
            for row in candidates(proposals(im, model), model, rails.depth):
                limit = max(limit, confidence(logits(net, im, row)))
        return cls(model, rails.depth, net, len(data[1]), limit)

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "shape", "positive", "complete"), prior)
        if prior.any():
            return result
        for row in candidates(proposals(image, self.model), self.model, self.depth):
            scores = logits(self.net, image, row)
            result["shape"] = result["shape"] | project(
                row, prior.shape, self.model.width
            )
            if scores.max() > 0:
                mask = project(row, prior.shape, self.model.width, scores.argmax())
                result["positive"] = result["positive"] | mask
                if confidence(scores) > self.limit:
                    result["complete"] = result["complete"] | mask
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    headless: Headless | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        layer = base
        while layer is not None and not isinstance(layer, length_model.Inspector):
            layer = getattr(layer, "base", None)
        return cls(
            base,
            Headless.learn(
                layer.lengths if layer else None,
                base.base.base.rails,
                images,
                valid,
                seed,
            ),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.headless is None
            else self.headless.options(image, prior)["complete"]
        )
