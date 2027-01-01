"""Look for a partner using foreground evidence independent of hue."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_link as link
from .shared_pairspan import chroma


def cues(image):
    h, w = image.shape[:2]
    g = (
        cv.resize(
            cv.cvtColor(image, cv.COLOR_BGR2GRAY),
            (160, max(1, round(h * 160 / w))),
            interpolation=cv.INTER_AREA,
        ).astype("f")
        / 255
    )
    kernel = np.ones((5, 5), "B")
    return np.stack(
        [
            g,
            cv.blur(g, (5, 5)),
            cv.blur(g * g, (5, 5)),
            cv.erode(g, kernel),
            cv.dilate(g, kernel),
        ],
        2,
    )


def grid(field):
    y, x = np.indices(field.shape[:2])
    return np.stack([x, y], 2)


@torch.no_grad()
def bodies(net, field):
    mask = (net(torch.tensor(field)).numpy()[:, :, 0] > 0).astype("B")
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((5, 5), "B"))
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((3, 3), "B"))
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    return [labels == k for k in 1 + np.argsort(-stats[1:, 4])[:2]]


@dataclass
class Casing:
    net: nn.Module
    axis: np.ndarray
    area: float
    extent: float
    fraction: float

    @classmethod
    def learn(cls, pair, images, seed):
        if pair is None:
            return None
        xx = []
        yy = []
        delta = []
        for im in images:
            f = cues(im)
            p = pair.points(im)
            delta.append(p[1] - p[0])
            dist = np.linalg.norm(grid(f)[:, :, None] - p, axis=-1).min(-1)
            inner = f[dist < 0.07 * pair.scale]
            outer = f[dist > 0.4 * pair.scale][::50]
            xx.extend([inner, outer])
            yy.extend([np.ones(len(inner)), np.zeros(len(outer))])
        x = torch.tensor(np.vstack(xx))
        y = torch.tensor(np.concatenate(yy), dtype=torch.float32)
        if not y.any() or y.all():
            return None
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(5, 16), nn.Tanh(), nn.Linear(16, 1))
            opt = torch.optim.Adam(net.parameters(), lr=0.04)
            for _ in range(250):
                loss = nn.functional.binary_cross_entropy_with_logits(
                    net(x).flatten(), y
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        axis = np.linalg.svd(delta, full_matrices=False)[2][0]
        rows = []
        for im in images:
            field = chroma(im)
            masks = bodies(net, cues(im))
            if len(masks) != 2:
                return None
            for m in masks:
                rows.append(
                    [
                        m.sum(),
                        np.ptp(grid(field)[m] @ axis) + 1,
                        (field[m] > pair.level).mean(),
                    ]
                )
        area, extent, fraction = np.median(rows, axis=0)
        if not fraction or np.percentile(np.array(rows)[:, 0], 10) < 0.3 * area:
            return None
        return cls(net.eval(), axis, area, extent, fraction)

    def options(self, pair, image, prior, *, check_presence=True):
        result = dict.fromkeys(("prior", "missing", "complete"), prior)
        points = pair.points(image)
        if len(points) != 1 or prior.all():
            return result
        p = points[0]
        u = self.axis * np.sign((pair.center - p) @ self.axis)
        axes = np.array([u, [-u[1], u[0]]])
        field = chroma(image)
        coords = grid(field)
        along, across = np.moveaxis((coords - p) @ axes.T, -1, 0)
        mask = np.zeros_like(field)
        for m in bodies(self.net, cues(image)) if check_presence else ():
            if m.sum() < 0.3 * self.area or along[m].mean() < 0.5 * pair.scale:
                continue
            if (field[m] > pair.level).mean() < 0.5 * self.fraction:
                cv.fillConvexPoly(mask, cv.convexHull(coords[m].astype("i")), 1)
                result["complete"] = cv.resize(
                    mask, prior.shape[::-1], interpolation=cv.INTER_NEAREST
                ).astype(bool)
            return result

        # Transfer the attachment offset from the visible body to the free tip.
        colored = field > 0.74 * pair.level
        if not colored.any():
            return result
        tip = np.percentile(along[colored], 99.5)
        near = colored & (along > 0.5 * self.extent) & (along < 0.8 * self.extent)
        far = colored & (along > tip - 0.12 * self.extent)
        side = colored & (abs(along) < 0.3 * self.extent)
        if tip < 0.5 * pair.scale or not (near.any() and far.any() and side.any()):
            return result
        offset = np.median(across[far]) - np.median(across[near])
        lo, hi = np.percentile(across[side], [1, 99])
        mask = (
            (abs(along - tip) <= self.extent / 2)
            & (across >= lo + offset)
            & (across <= hi + offset)
        )
        result["complete"] = result["missing"] = cv.resize(
            mask.astype("B"), prior.shape[::-1], interpolation=cv.INTER_NEAREST
        ).astype(bool)
        return result


@dataclass
class Inspector:
    base: link.Inspector
    casing: Casing | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = link.Inspector.learn(sources, images, valid, seed)
        return cls(base, Casing.learn(base.base.pair, images, seed))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.casing is None
            else self.casing.options(self.base.base.pair, image, prior)["complete"]
        )
