"""Learn whether a patch fits its surroundings from intact and exchanged examples."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def patches(image):
    h, w = image.shape[:2]
    size = (w // 4, h // 4)
    rgb = image.astype("f") / 128 - 1
    mean = cv.resize(rgb, size, interpolation=cv.INTER_AREA)
    var = cv.resize(rgb**2, size, interpolation=cv.INTER_AREA) - mean**2
    return np.dstack((mean, 2 * np.sqrt(var.clip(0))))


def context(data, index, position):
    # Gather a ring at two distances without reading any query pixels.
    _, h, w, _ = data.shape
    image = index // (h * w)
    y = index // w % h
    x = index % w
    step = torch.tensor([-1, 0, 1])
    offsets = torch.cartesian_prod(step, step)
    offsets = torch.cat([offsets[:4], offsets[5:]])
    offsets = torch.cat([offsets, offsets * 3])
    v = (y[:, None] + offsets[:, 0]).clamp(0, h - 1)
    u = (x[:, None] + offsets[:, 1]).clamp(0, w - 1)
    neighbors = data[image[:, None], v, u]
    neighbors[(v == y[:, None]) & (u == x[:, None])] = 0
    coords = torch.stack([y / h, x / w], 1) * 2 - 1
    return torch.cat(
        [neighbors.flatten(1), coords if position else torch.zeros_like(coords)], 1
    )


class Agreement(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(98, 80), nn.SiLU(), nn.Linear(80, 48), nn.SiLU()
        )
        self.readout = nn.Sequential(
            nn.Linear(54, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1)
        )

    def forward(self, near, query):
        return self.readout(torch.cat([self.encode(near), query], 1))[:, 0]

    @classmethod
    def learn(cls, data, seed, position, steps=1800):
        torch.manual_seed(seed)
        model = cls()
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        flat = data.view(-1, 6)
        for step in range(steps):
            ids = torch.randint(len(flat), (512,))
            x = context(data, ids, position)
            normal = flat[ids]
            altered = normal.roll(1, 0)
            altered[256:] = normal[256:] + 0.25 * torch.randn_like(normal[256:])
            altered[256:, :3].clamp_(-1, 1)
            altered[256:, 3:].clamp_(0, 2)
            query = torch.cat([normal, altered])
            output = model(x.repeat(2, 1), query)
            loss = nn.functional.binary_cross_entropy_with_logits(
                output, torch.arange(len(query)).ge(512).float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()

    @torch.no_grad()
    def field(self, image, position):
        data = torch.from_numpy(patches(image))[None]
        query = data.view(-1, 6)
        out = [
            self(context(data, ids, position), query[ids])
            for ids in torch.arange(len(query)).split(4096)
        ]
        return torch.cat(out).numpy().reshape(data.shape[1:3])


def fields(raw):
    return {str(w): cv.blur(raw, (w, w)) for w in (1, 3, 7)}


def grow(field, limit, shape):
    seeds = field > limit
    if not seeds.any():
        return np.zeros(shape, bool)
    support = field > min(limit, 0.5 * (limit + np.median(field)))
    _, labels = cv.connectedComponents(np.uint8(support))
    mask = np.isin(labels, np.unique(labels[seeds]))
    return cv.resize(mask.astype("f"), shape[::-1]) > 0.5


def refine(raw, wide, limit):
    seeds = wide > limit
    if not seeds.any():
        return {}
    support = cv.dilate(np.uint8(seeds), np.ones((7, 7), "uint8")) > 0
    return {
        "peak": seeds,
        "positive": support & (raw > 0),
        "fine": support & (cv.blur(raw, (3, 3)) > 0),
        "strong": support & (cv.blur(raw, (3, 3)) > 1),
    }


@dataclass
class PatchAgreement:
    models: dict
    limits: dict
    stats: dict

    @classmethod
    def learn(cls, train, val, seed):
        data = torch.from_numpy(np.stack([patches(im) for im in train]))
        models = {
            name: Agreement.learn(data, seed, name == "location")
            for name in ("local", "location")
        }
        result = cls(models, {}, {})
        fields = np.stack([result.scores(im)["average"] for im in train[::4]])
        mean = fields.mean(0)
        var = fields.var(0)
        for width in (1, 7):
            m = cv.blur(mean, (width, width))
            sd = np.sqrt(
                np.clip(cv.blur(var + mean**2, (width, width)) - m**2, 0, None)
            )
            result.stats["z" + str(width)] = (m, sd + np.median(sd) + 1e-4)
        for im in val:
            for k, field in result.fields(im).items():
                result.limits[k] = max(
                    result.limits.get(k, -np.inf), float(field.max())
                )
        return result

    def scores(self, image):
        raw = {
            name: model.field(image, name == "location")
            for name, model in self.models.items()
        }
        avg = (raw["local"] + raw["location"]) / 2
        raw["average"] = avg
        raw.update({k: (avg - m) / s for k, (m, s) in self.stats.items()})
        return raw

    def fields(self, image):
        return {
            name + "_" + scale: field
            for name, raw in self.scores(image).items()
            for scale, field in fields(raw).items()
        }

    def masks(self, image, boundary=None):
        scores = self.fields(image)
        shape = image.shape[:2]
        out = {k: grow(field, self.limits[k], shape) for k, field in scores.items()}
        for name in ("local", "location", "average", "z1", "z7"):
            key = name + "_7"
            for mode, m in refine(
                scores[name + "_1"], scores[key], self.limits[key]
            ).items():
                out[name + "_" + mode] = cv.resize(m.astype("f"), shape[::-1]) > 0.5
        if boundary is not None:
            out["learned"] = boundary.mask(scores, self.limits["average_7"], shape)
        return out


def damaged(image, rng):
    """Place a simulated change in the full scene to preserve image coordinates."""
    from .discontinuity import corrupt

    side = 128
    y, x = (4 * rng.integers(0, (np.array(image.shape[:2]) - side) // 4 + 1)).tolist()
    patch = image[y : y + side, x : x + side]
    altered, alpha = corrupt(patch, rng)
    output = image.copy()
    output[y : y + side, x : x + side] = altered
    return (
        output,
        (slice(y // 4, y // 4 + 32), slice(x // 4, x // 4 + 32)),
        cv.resize(alpha, (32, 32), interpolation=cv.INTER_AREA),
    )


class Boundary(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 1, 3, padding=1),
        )

    def forward(self, x):
        return self.net(x[:, None].clamp(-12, 12) / 4)[:, 0]

    @classmethod
    def learn(cls, model, train, seed):
        rng = np.random.default_rng(seed)
        inputs = []
        labels = []
        for image in train:
            changed, roi, truth = damaged(image, rng)
            inputs.append(model.scores(changed)["average"][roi])
            labels.append(truth)
        torch.manual_seed(seed)
        net = cls()
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        data = torch.from_numpy(np.stack(inputs))
        target = torch.from_numpy(np.stack(labels))
        for _ in range(500):
            ids = torch.randint(len(data), (16,))
            pred = net(data[ids])
            loss = nn.functional.binary_cross_entropy_with_logits(
                pred, target[ids], pos_weight=torch.tensor(4.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()

    @torch.no_grad()
    def mask(self, scores, limit, shape):
        peaks = scores["average_7"] > limit
        if not peaks.any():
            return np.zeros(shape, bool)
        support = cv.dilate(np.uint8(peaks), np.ones((7, 7), "uint8")) > 0
        pred = self(torch.from_numpy(scores["average_1"])[None])[0].numpy()
        return cv.resize(np.float32(support & (pred > 0)), shape[::-1]) > 0.5
