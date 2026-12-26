"""Learn to complete missing portions of repeated foreground silhouettes."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .axial_detail import Anchors
from .discontinuity import SurfaceNet
from .landmark_support import field


def samples(train, table):
    anchors = Anchors.learn(train, table)
    if anchors is None:
        return None
    candidates = []
    for i, im in enumerate(train):
        binary = np.uint8(field(table, im) > anchors.level)
        _, labels, stats, centers = cv.connectedComponentsWithStats(binary)
        for j in np.flatnonzero(stats[1:, 4] > 32) + 1:
            x, y, w, h, area = stats[j]
            pts = (
                np.argwhere(labels[y : y + h, x : x + w] == j)[:, ::-1]
                + [x, y]
                - centers[j]
            )
            axis = np.linalg.eigh(np.cov(pts.T))[1][:, -1]
            candidates.append((i, centers[j], axis, area, np.ptp(pts @ axis)))
    if not candidates:
        return None
    areas = np.array([c[3] for c in candidates])
    typical = np.median(areas[areas > np.percentile(areas, 75) / 2])
    parts = [c for c in candidates if 0.8 * typical < c[3] < 1.2 * typical]
    if not parts:
        return None
    length = np.median([c[-1] for c in parts])
    return parts, float(24 / length), anchors.level


def example(im, table, level, center, axis, scale, rng, erase):
    transform = cv.getRotationMatrix2D(
        tuple(center), rng.uniform(0, 360), scale * rng.uniform(0.94, 1.06)
    )
    origin = rng.uniform(23, 41, 2)
    transform[:, 2] += origin - center
    crop = cv.warpAffine(im, transform, (64, 64), borderMode=cv.BORDER_REFLECT)
    if not erase:
        return crop, np.zeros((64, 64), "f")
    mask = field(table, crop) > level
    _, labels = cv.connectedComponents(np.uint8(mask))
    y, x = np.ogrid[:64, :64]
    dist = (x - origin[0]) ** 2 + (y - origin[1]) ** 2
    if not mask.any():
        return crop, np.zeros((64, 64), "f")
    part = labels == labels.ravel()[np.argmin(np.where(mask, dist, np.inf))]
    direction = transform[:, :2] @ axis
    direction *= rng.choice([-1, 1]) / np.linalg.norm(direction)
    u = direction[0] * (x - origin[0]) + direction[1] * (y - origin[1])
    v = direction[1] * (x - origin[0]) - direction[0] * (y - origin[1])
    start = np.quantile(u[part], rng.uniform(0.24, 0.91))
    cut = u + v * rng.uniform(-0.45, 0.45) > start
    # Erase only the selected object. Halo removal prevents a bright outline
    # from revealing the answer to the network.
    halo = cv.dilate(np.uint8(part), np.ones((5, 5), np.uint8)) > 0
    alpha = cv.GaussianBlur(np.float32(halo & cut), (3, 3), 0.55)
    local = crop[(dist < 22**2) & ~halo]
    if not len(local):
        return crop, np.zeros((64, 64), "f")
    fill = np.median(local, 0) + rng.normal(0, 2, (64, 64, 1))
    changed = crop + alpha[..., None] * (fill - crop)
    return np.uint8(changed.clip(0, 255)), np.float32(part & cut)


@dataclass
class Completion:
    net: object
    scale: float
    limits: dict

    @classmethod
    def learn(cls, train, val, table, seed, steps=1100):
        data = samples(train, table)
        if data is None:
            return None
        parts, scale, level = data
        rng = np.random.default_rng(seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = SurfaceNet().to(memory_format=torch.channels_last)
            opt = torch.optim.AdamW(net.parameters(), lr=0.004)
            for i in range(steps):
                if i == steps * 4 // 5:
                    opt.param_groups[0]["lr"] = 0.0006
                batch = []
                for j, k in enumerate(rng.integers(len(parts), size=14)):
                    idx, center, axis, _, _ = parts[k]
                    batch.append(
                        example(
                            train[idx], table, level, center, axis, scale, rng, j % 3
                        )
                    )
                x, y = map(np.stack, zip(*batch, strict=True))
                logits = net(torch.from_numpy(x))
                loss = F.binary_cross_entropy_with_logits(
                    logits,
                    F.avg_pool2d(torch.from_numpy(y), 2),
                    pos_weight=torch.tensor(3.0),
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        model = cls(net.eval(), scale, {"scale": scale})
        scores = [model.fields(im)[1] for im in val]
        model.limits["max"] = np.max(scores, axis=0).tolist()
        return model

    def fields(self, image):
        small = cv.resize(
            image, None, fx=self.scale, fy=self.scale, interpolation=cv.INTER_AREA
        )
        logits = np.mean(
            [np.rot90(self.net.raw(np.rot90(small, i).copy()), -i) for i in range(4)], 0
        )
        p = 1 / (1 + np.exp(-logits.clip(-60, 60)))
        _, labels = cv.connectedComponents(np.uint8(p > 0.3))
        mass = np.bincount(labels.ravel(), weights=(p**2).ravel())
        mass[0] = 0
        return (labels, mass, p), [mass.max(), float(p.max())]

    def masks(self, image):
        (labels, mass, p), scores = self.fields(image)
        out = {}
        for i, name in enumerate(("mass", "peak")):
            if scores[i] <= self.limits["max"][i]:
                continue
            j = mass.argmax() if i == 0 else labels.ravel()[p.argmax()]
            if not j:
                continue
            full = cv.resize(np.where(labels == j, p, 0), image.shape[1::-1])
            for t in (0.15, 0.3, 0.5, 0.7):
                out[f"{name}_{t}"] = full > t
        return out
