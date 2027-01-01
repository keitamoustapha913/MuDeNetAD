"""Learn surface disruptions on automatically discovered repeated items."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_corner as previous
from . import shared_portions as spo


def cuts(im, part):
    out = []
    for r, y, x in spo.peaks(spo.field(im), part.region):
        if not 0.65 * part.radius < r < 1.35 * part.radius:
            continue
        side = round(2 * part.radius * im.shape[1] / part.region.shape[1])
        a = int((x + 0.5) * im.shape[1] / part.region.shape[1]) - side // 2
        b = int((y + 0.5) * im.shape[0] / part.region.shape[0]) - side // 2
        if (
            side < 2
            or min(a, b) < 0
            or b + side > im.shape[0]
            or a + side > im.shape[1]
        ):
            continue
        out.append(
            (
                a,
                b,
                side,
                cv.resize(
                    im[b : b + side, a : a + side],
                    (80, 80),
                    interpolation=cv.INTER_AREA,
                ),
            )
        )
    return out


def edits(im, rng):
    h, w = im.shape[:2]
    x, y = rng.integers(10, 70, 2)
    a, b = rng.integers(4, 17), rng.integers(2, 10)
    mask = cv.ellipse(
        np.zeros((h, w), "f"),
        (int(x), int(y)),
        (int(a), int(b)),
        float(rng.uniform(0, 180)),
        0,
        360,
        1,
        -1,
    )
    mask = cv.GaussianBlur(mask, (0, 0), 1) + cv.resize(
        rng.normal(0, 0.15, (15, 15)).astype("f"), (w, h)
    )
    mask = (mask > 0.5).astype("f")
    alpha = cv.GaussianBlur(mask, (0, 0), rng.uniform(0.4, 1.4))[..., None]
    z = np.roll(im.astype("f"), rng.integers(-20, 21, 2), axis=(0, 1))
    z = z + rng.normal(0, 20, 3) + rng.choice([-1, 1]) * rng.uniform(25, 95)
    return np.clip(im * (1 - alpha) + alpha * z, 0, 255).astype("B"), mask


def scarin(ims):
    t = torch.from_numpy(np.stack(ims)).float().permute(0, 3, 1, 2) / 127.5 - 1
    d = t - torch.nn.functional.avg_pool2d(t, 7, 1, 3, count_include_pad=False)
    return torch.cat([t, d * 6], 1)


@torch.random.fork_rng(devices=[])
def scartrain(ims, seed, steps=250):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = nn.Sequential(
        nn.Conv2d(6, 16, 5, 2, 2),
        nn.ReLU(),
        nn.Conv2d(16, 24, 3, 1, 1),
        nn.ReLU(),
        nn.Conv2d(24, 24, 3, 1, 2, dilation=2),
        nn.ReLU(),
        nn.Conv2d(24, 16, 3, 1, 4, dilation=4),
        nn.ReLU(),
        nn.Conv2d(16, 1, 1),
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.004)
    for j in range(steps):
        batch = [edits(ims[i], rng) for i in rng.integers(len(ims), size=12)]
        pred = model(scarin([a for a, m in batch]))[:, 0]
        truth = torch.from_numpy(np.stack([m[::2, ::2] for a, m in batch]))
        loss = nn.functional.binary_cross_entropy_with_logits(
            pred, truth, pos_weight=torch.tensor(12.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def scarfields(model, crops):
    y, x = np.ogrid[:40, :40]
    with torch.no_grad():
        return (
            [
                cv.GaussianBlur(row, (5, 5), 1)
                * ((y - 19.5) ** 2 + (x - 19.5) ** 2 < 18**2)
                for row in model(scarin([c[-1] for c in crops]))[:, 0].sigmoid().numpy()
            ]
            if crops
            else []
        )


def responses(net, crops):
    views = []
    for k in range(4):
        turned = [(x, y, s, np.rot90(m, k)) for x, y, s, m in crops]
        views.append([np.rot90(z, -k) for z in scarfields(net, turned)])
    y, x = np.ogrid[:40, :40]
    # Give near-edge responses less influence as neighboring items enter the crop.
    taper = np.clip((20 - np.hypot(y - 19.5, x - 19.5)) / 7, 0, 1).astype("f")
    for scores in zip(*views, strict=True):
        average = np.mean(scores, axis=0)
        yield {
            "peak": scores[0],
            "rotated": average,
            "center": scores[0] * taper,
            "complete": average * taper,
        }


def project(field, limit, side):
    if field.max() <= limit:
        return None
    g = cv.resize(field, (side, side))
    _, labels = cv.connectedComponents((g > 0.5 * limit).astype("B"))
    return np.isin(labels, np.unique(labels[g > 0.98 * limit]))


@dataclass
class Scars:
    parts: list
    net: nn.Module
    limits: dict
    samples: int

    @classmethod
    def learn(cls, parts, images, valid, seed):
        crops = [c[-1] for im in images for part in parts for c in cuts(im, part)]
        if not crops:
            return None
        net = scartrain(crops, seed)
        limits = {}
        for im in valid:
            for part in parts:
                for row in responses(net, cuts(im, part)):
                    for key, m in row.items():
                        limits[key] = max(limits.get(key, 0), float(m.max()))
        if not limits or min(limits.values()) <= 0:
            return None
        return cls(parts, net, limits, len(crops))

    def options(self, image, prior):
        result = {"prior": prior, **dict.fromkeys(self.limits, prior)}
        if prior.any():
            return result
        for part in self.parts:
            crops = cuts(image, part)
            for (a, b, side, _), row in zip(
                crops, responses(self.net, crops), strict=True
            ):
                for key, m in row.items():
                    mask = project(m, self.limits[key], side)
                    if mask is not None:
                        if result[key] is prior:
                            result[key] = prior.copy()
                        result[key][b : b + side, a : a + side] |= mask
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    scars: Scars | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        layer = base
        while layer is not None and not isinstance(layer, spo.Inspector):
            layer = getattr(layer, "base", None)
        return cls(
            base,
            Scars.learn(layer.parts, images, valid, seed)
            if layer and layer.parts
            else None,
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.scars is None
            else self.scars.options(image, prior)["complete"]
        )
