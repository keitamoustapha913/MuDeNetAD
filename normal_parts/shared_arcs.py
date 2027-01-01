"""Learn missing arcs from simulated losses of material on recurring parts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_rhythm as previous
from . import shared_roaming as roaming
from .shared_extras import Extras
from .shared_lengths import Inspector as LengthInspector

ANGLES = 128


def sample(image, centers, size):
    theta = np.arange(ANGLES) * 2 * np.pi / ANGLES
    coords = (
        centers[:, None, None, :]
        + np.arange(size)[:, None, None] * np.c_[np.cos(theta), np.sin(theta)]
    )
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    return cv.remap(
        gray, coords.reshape(-1, ANGLES, 2).astype("f"), None, cv.INTER_LINEAR
    ).reshape(len(centers), size, ANGLES)


def locate(image, model, size):
    moving = model.types.moving
    thumb = roaming.thumb(image)
    scores, centers = roaming.dense(moving.net, [thumb], moving.template)
    n = moving.count
    if centers.shape[1] < n:
        return None
    scale = np.array(image.shape[1::-1]) / thumb.shape[::-1]
    xy = (centers[0, : n + 1, ::-1] + 0.5) * scale - 0.5
    fields = sample(image, xy, size)
    # A broken part can give two nearby peaks. Prefer the clearer annulus.
    if (
        len(xy) > n
        and scores[0, n - 1] - scores[0, n] <= 1
        and np.linalg.norm(xy[n - 1] - xy[n]) <= len(moving.template) * max(scale)
    ):
        profile = np.median(fields[n - 1 : n + 1], axis=2)
        contrast = profile[:, round(0.45 * size) : round(0.67 * size)].mean(
            1
        ) - profile[:, : round(0.27 * size)].mean(1)
        if contrast[1] > contrast[0]:
            fields[n - 1] = fields[n]
            xy[n - 1] = xy[n]
    return xy[:n], fields[:n]


@torch.random.fork_rng(devices=[])
def train(fields, seed):
    torch.manual_seed(seed)
    size = fields.shape[-2]
    x = torch.tensor(fields.reshape(-1, size, ANGLES), dtype=torch.float32) / 255
    net = nn.Sequential(nn.Linear(size, 24), nn.SiLU(), nn.Linear(24, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(250):
        n = 1024
        intact = x[torch.randint(len(x), (n,)), :, torch.randint(ANGLES, (n,))]
        center = x[
            torch.randint(len(x), (n,)),
            : round(0.27 * size),
            torch.randint(ANGLES, (n,)),
        ]
        fill = nn.functional.interpolate(center[:, None], size=size, mode="linear")[
            :, 0
        ]
        missing = torch.rand(n) < 0.5
        alpha = torch.rand(n, 1) * 0.35
        damaged = fill * (1 - alpha) + intact * alpha
        inputs = torch.where(missing[:, None], damaged, intact)
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(inputs)[:, 0], missing.float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def smooth(values, radius):
    return np.mean([np.roll(values, j, -1) for j in range(-radius, radius + 1)], 0)


@torch.no_grad()
def evidence(net, fields):
    size = fields.shape[-2]
    prob = (
        net(torch.tensor(fields, dtype=torch.float32).transpose(-1, -2) / 255)
        .sigmoid()
        .numpy()[..., 0]
    )
    opening = fields[..., : size // 4, :]
    plug = opening.mean((-2, -1)) + opening.std((-2, -1))
    dark = -fields[..., size // 3 : round(0.76 * size), :].max(-2).astype("f")
    return prob, plug, dark


def project(shape, center, bounds, active=None):
    y, x = np.ogrid[: shape[0], : shape[1]]
    dx = x - center[0]
    dy = y - center[1]
    distance = np.hypot(dx, dy)
    inner, outer = bounds
    if active is None:
        return distance < inner - 1
    angles = np.rint(np.arctan2(dy, dx) * ANGLES / (2 * np.pi)).astype("i") % ANGLES
    return (distance >= inner) & (distance <= outer) & active[angles]


@dataclass
class Arcs:
    model: Extras
    size: int
    bounds: tuple[int, int]
    net: nn.Module
    limits: tuple[float, float, float]

    @classmethod
    def learn(cls, lengths, images, valid, seed):
        if lengths is None or lengths.width < 12 or not len(images) or not len(valid):
            return None
        model = lengths.model
        radii = np.concatenate(
            [
                np.hypot(*(np.array(np.where(mask)) - (len(mask) - 1) * 0.5))
                for _, mask in model.references
            ]
        )
        if not len(radii):
            return None
        bounds = round(float(np.percentile(radii, 2))), int(np.ceil(radii.max()))
        if bounds[0] < 2 or bounds[1] >= lengths.width:
            return None
        bank = [locate(im, model, lengths.width) for im in [*images, *valid]]
        if any(b is None for b in bank):
            return None
        fields = np.stack([b[1] for b in bank])
        net = train(fields[: len(images)], seed)
        prob, plug, dark = evidence(net, fields)
        limits = smooth(prob, 8).max(), plug.max(), smooth(dark, 8).max()
        return cls(model, lengths.width, bounds, net, limits)

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "brightness", "neural", "complete"), prior)
        if prior.any():
            return result
        data = locate(image, self.model, self.size)
        if data is None:
            return result
        xy, fields = data
        prob, plug, dark = evidence(self.net, fields)
        for key, signal, limit, cut in [
            ("brightness", dark, self.limits[2], self.limits[2]),
            ("neural", prob, self.limits[0], 0.5),
        ]:
            score = smooth(signal, 8).max(1)
            if score.max() > limit:
                j = score.argmax()
                active = smooth(signal[j], 3) > cut
                result[key] = project(prior.shape, xy[j], self.bounds, active)
        result["complete"] = result["neural"]
        if plug.max() > self.limits[1]:
            result["complete"] = project(prior.shape, xy[plug.argmax()], self.bounds)
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    arcs: Arcs | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        layer = base
        while layer is not None and not isinstance(layer, LengthInspector):
            layer = getattr(layer, "base", None)
        return cls(
            base, Arcs.learn(layer.lengths if layer else None, images, valid, seed)
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior if self.arcs is None else self.arcs.options(image, prior)["complete"]
        )
