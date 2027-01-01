"""Learn occupied pixels in closed outlines from healthy compact parts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_enclosure as region_model
from . import shared_extras as extras
from . import shared_roaming as roaming
from . import shared_secondspan as spans
from . import shared_subtypes as sub


def edged(im, region):
    g = cv.GaussianBlur(cv.cvtColor(im, cv.COLOR_BGR2GRAY), (0, 0), 1.2)
    out = []
    for hi in [45, 90, 135, 180]:
        edge = cv.Canny(g, hi * 0.4, hi, L2gradient=True)
        m = cv.morphologyEx(
            edge, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
        )
        for c in cv.findContours(m, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            a = cv.contourArea(c)
            if a < 16:
                continue
            p = cv.arcLength(c, True)
            v = 4 * np.pi * a / p**2
            if v < 0.4 or not region[c[:, 0, 1], c[:, 0, 0]].all():
                continue
            out.append((min(cv.minAreaRect(c)[1]) * np.sqrt(v), c))
    return sorted(out, key=lambda a: -a[0])


def carve(rows, c, shape):
    a = cv.contourArea(c)
    outer = cv.drawContours(np.zeros(shape, "B"), [c], -1, 1, -1)
    holes = []
    for _, other in rows:
        if (
            cv.contourArea(other) < a * 0.75
            and outer[other[:, 0, 1], other[:, 0, 0]].all()
        ):
            holes.append(other)
    hollow = outer.copy()
    for h in holes:
        cv.drawContours(hollow, [h], -1, 0, -1)
    return outer, hollow


def outset(im, centers, ex):
    size = len(ex.types.moving.template)
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    f, _ = sub.profiles(im, centers, size)
    lab = sub.probs(ex.types.classifier, f).argmax(-1)
    xy, shape = extras.native(im, centers, size)
    known = np.stack(
        [
            extras.place(g, pt, *ex.references[j], max(1, round(max(shape) / size)))
            for pt, j in zip(xy, lab, strict=True)
        ]
    ).any(0)
    return known, xy


def outfeatures(im, rows, c):
    x, y, w, h = cv.boundingRect(c)
    box = np.s_[y : y + h, x : x + w]
    outer, hollow = carve(rows, c, im.shape[:2])
    g = cv.cvtColor(im[box], cv.COLOR_BGR2GRAY).astype("f")
    a = outer[box]
    t = hollow[box]
    dist = cv.distanceTransform(
        cv.copyMakeBorder(a, 1, 1, 1, 1, cv.BORDER_CONSTANT, value=0), cv.DIST_L2, 5
    )[1:-1, 1:-1]
    d = dist / max(1.0, dist.max())
    z = (g - g[a > 0].mean()) / (g[a > 0].std() + 1)
    return box, a, np.stack([z, g / 128 - 1, d, t], 2)


@torch.random.fork_rng(devices=[])
def train(pts, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    x = torch.tensor(np.concatenate([a for a, _ in pts]))
    y = torch.tensor(np.concatenate([b for _, b in pts]), dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for i in range(300):
        idx = torch.randint(len(y), (2048,))
        loss = nn.functional.binary_cross_entropy_with_logits(net(x[idx])[:, 0], y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@dataclass
class Outsize:
    net: nn.Module
    region: np.ndarray
    limit: float
    samples: int

    @classmethod
    def learn(cls, ex, area, images, valid, seed):
        if ex is None or area is None or not len(images) or not len(valid):
            return None
        region = (
            cv.resize(area, images[0].shape[1::-1], interpolation=cv.INTER_NEAREST) > 0
        )
        moving = ex.types.moving
        _, centers = roaming.dense(
            moving.net, list(map(roaming.thumb, images)), moving.template
        )
        samples = []
        largest = 0.0
        for i, im in enumerate([*images, *valid]):
            rows = edged(im, region)
            if not rows:
                continue
            largest = max(largest, rows[0][0])
            if i >= len(images):
                continue
            known, points = outset(im, centers[i, : moving.count], ex)
            for x, y in points:
                for _, c in rows:
                    if cv.pointPolygonTest(c, (float(x), float(y)), False) < 0:
                        continue
                    box, a, f = outfeatures(im, rows, c)
                    mask = known[box]
                    if (mask & a).sum() > 0.35 * a.sum():
                        samples.append((f[a > 0], mask[a > 0]))
                    break
        if not samples or not largest:
            return None
        margin = region.shape[1] / area.shape[1]
        return cls(train(samples, seed), region, largest + margin, len(samples))

    @torch.no_grad()
    def options(self, image):
        solid = np.zeros_like(self.region)
        hollow = np.zeros_like(solid)
        learned = np.zeros_like(solid)
        rows = edged(image, self.region)
        for score, c in rows:
            if score <= self.limit:
                break
            box, a, f = outfeatures(image, rows, c)
            # Ignore repeat traces of a stronger boundary across edge thresholds.
            if (solid[box] & a).sum() > 0.5 * a.sum():
                continue
            solid[box] |= a > 0
            hollow[box] |= f[:, :, 3] > 0
            learned[box] |= (a > 0) & (self.net(torch.tensor(f)).numpy()[:, :, 0] > 0)
        return solid, hollow, learned

    def predict(self, image):
        return self.options(image)[-1]


@dataclass
class Inspector:
    base: spans.Inspector
    outsize: Outsize | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = spans.Inspector.learn(sources, images, valid, seed)
        prior = base.base
        if prior.base.extras is None:
            return cls(base, None)
        model = prior.base.extras.types.moving
        area = (
            prior.lengths.area
            if prior.lengths is not None
            else region_model.discover(model, images, valid)
        )
        return cls(base, Outsize.learn(prior.base.extras, area, images, valid, seed))

    def predict(self, image):
        if self.outsize is None:
            return self.base.predict(image)
        # Keep fine color and inventory signals. Coarse regional predictions
        # can cover most of a freely moving set when a single part is unusual.
        lengths = self.base.base
        inventory = lengths.base
        types = inventory.base
        roaming_layer = types.base
        detail = roaming_layer.base.base.detail
        mask = self.outsize.predict(image) | dict(detail.options(image)).get(
            "network", False
        )
        for detector in (
            roaming_layer.moving,
            types.types,
            inventory.extras,
            lengths.lengths,
            self.base.remainder,
        ):
            if detector is not None:
                mask |= detector.predict(image)
        return mask
