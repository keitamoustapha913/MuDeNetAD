"""Find erased fragments without requiring a successful part match at inference."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .discontinuity import SurfaceNet
from .patch_search import PatchSearch


def example(image, center, rng, erase):
    angle = rng.uniform(-180, 180)
    origin = rng.uniform(21, 43, 2)
    transform = cv.getRotationMatrix2D(tuple(center), angle, rng.uniform(0.9, 1.1))
    transform[:, 2] += origin - center
    crop = cv.warpAffine(image, transform, (64, 64), borderMode=cv.BORDER_REFLECT)
    if not erase:
        return crop, np.zeros((64, 64), "f")
    y, x = np.ogrid[:64, :64]
    u, v = x - origin[0], y - origin[1]
    theta = rng.uniform(-np.pi, np.pi)
    along = u * np.cos(theta) + v * np.sin(theta)
    across = v * np.cos(theta) - u * np.sin(theta)
    width = rng.uniform(2, 14)
    remove = (
        (along > rng.uniform(-1, 6))
        & (abs(across) < width + along * rng.uniform(-0.1, 0.4))
        & (u * u + v * v < 15**2)
    )
    alpha = cv.GaussianBlur(remove.astype("f"), (5, 5), rng.uniform(0.35, 0.8))
    bg = np.median(crop[u * u + v * v < 4**2], axis=0)
    fill = bg + rng.uniform(-12, 12) + rng.normal(0, 2, (64, 64, 1))
    diff = np.linalg.norm(crop.astype("f") - fill, axis=2)
    target = alpha * ((diff - 28) / 50).clip(0, 1)
    changed = crop + alpha[:, :, None] * (fill - crop)
    return np.uint8(changed.clip(0, 255)), target.astype("f")


class FragmentSearch:
    def __init__(self, net, scale):
        self.net = net
        self.scale = scale
        self.limits = {}

    @classmethod
    def learn(cls, train, val, seed, steps=900, search=None, *, exercise=example):
        search = search or PatchSearch.learn(train)
        if search is None:
            return None
        scale = 10 / (search.outer * max(train.shape[1:3]) / 192)
        images = [
            cv.resize(im, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
            for im in train
        ]
        centers = [search.locate(im)[:-1, :2].astype("f") * scale for im in train]
        rng = np.random.default_rng(seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = SurfaceNet().to(memory_format=torch.channels_last)
            opt = torch.optim.AdamW(net.parameters(), lr=0.004)
            for i in range(steps):
                if i == steps * 4 // 5:
                    opt.param_groups[0]["lr"] = 0.0006
                batch = []
                for j, k in enumerate(rng.integers(len(images), size=12)):
                    center = centers[k][rng.integers(len(centers[k]))]
                    if j % 4 == 0:
                        center = rng.random(2) * images[k].shape[1::-1]
                    batch.append(
                        exercise(images[k], center, rng, j % 3 != 0 and j % 4 != 0)
                    )
                x, y = map(np.stack, zip(*batch, strict=True))
                logits = net(torch.from_numpy(x))
                loss = F.binary_cross_entropy_with_logits(
                    logits,
                    F.avg_pool2d(torch.from_numpy(y), 2),
                    pos_weight=torch.tensor(5.0),
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        model = cls(net.eval(), scale)
        for group, ims in (("val", val), ("train", train)):
            model.limits[group] = np.max(
                [model.score(im)[1] for im in ims], axis=0
            ).tolist()
        return model

    def score(self, image):
        small = cv.resize(
            image, None, fx=self.scale, fy=self.scale, interpolation=cv.INTER_AREA
        )
        logits = np.mean(
            [np.rot90(self.net.raw(np.rot90(small, i).copy()), -i) for i in range(4)], 0
        )
        p = 1 / (1 + np.exp(-logits.clip(-60, 60)))
        _, labels = cv.connectedComponents(np.uint8(p > 0.5))
        mass = np.bincount(labels.ravel(), weights=(p**2).ravel())
        mass[0] = 0
        return (labels, mass, p), [mass.max(), float(p.max())]

    def masks(self, image):
        (labels, mass, p), _ = self.score(image)
        out = {}
        for name, limits in self.limits.items():
            for kind, keep in (
                ("mass", mass > limits[0]),
                ("peak", np.isin(np.arange(len(mass)), labels[p > limits[1]])),
            ):
                keep[0] = False
                if not keep.any():
                    continue
                mask = cv.resize((keep[labels]).astype("f"), image.shape[1::-1]) > 0.5
                for w in (1, 5, 9):
                    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (w, w))
                    out[f"{name}_{kind}_{w}"] = (
                        cv.dilate(mask.astype("uint8"), kernel) > 0
                    )
        return out
