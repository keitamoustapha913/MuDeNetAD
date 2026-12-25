"""Learn apparent size and verify object identity from transformed normal crops."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .patch_origin import appearances
from .region_damage import RegionDamage


def crops(im, row, radius, *, wide=False):
    size, span = (80, 4) if wide else (48, 2)
    side = max(1, int(span * radius))
    return np.stack(
        [
            cv.resize(
                cv.getRectSubPix(im, (side, side), tuple(pt)),
                (size, size),
                interpolation=cv.INTER_AREA,
            )
            for pt in row[:-1, :2].astype("f")
        ]
    )


def tensor(images):
    return torch.tensor(images).permute(0, 3, 1, 2).float() / 128 - 1


def fit_types(a, labels, count, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(3, 12, 5, 2, 2),
        nn.BatchNorm2d(12),
        nn.SiLU(),
        nn.Conv2d(12, 24, 3, 2, 1),
        nn.BatchNorm2d(24),
        nn.SiLU(),
        nn.Conv2d(24, 32, 3, 2, 1),
        nn.BatchNorm2d(32),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(32, count),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)

    y = torch.tensor(labels.flatten())
    for step in range(500):
        ids = torch.randint(len(y), (48,))
        data = a[ids]
        if step % 2:
            data = data.flip(2)
        if step % 3:
            data = data.transpose(2, 3)
        i, j = torch.randint(9, (2,))
        logits = net(data[:, :, i : i + 40, j : j + 40])
        loss = nn.functional.cross_entropy(logits, y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def fit_scale(a, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(3, 12, 5, 2, 2),
        nn.BatchNorm2d(12),
        nn.SiLU(),
        nn.Conv2d(12, 24, 3, 2, 1),
        nn.BatchNorm2d(24),
        nn.SiLU(),
        nn.Conv2d(24, 32, 3, 2, 1),
        nn.BatchNorm2d(32),
        nn.SiLU(),
        nn.Conv2d(32, 32, 3, 2, 1),
        nn.BatchNorm2d(32),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(32 * 4 * 4, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)

    for step in range(650):
        if step == 500:
            opt.param_groups[0]["lr"] = 0.0006
        ids = torch.randint(len(a), (48,))
        data = a[ids]
        angle = torch.rand(48) * 6.28
        scale = torch.rand(48) * 0.7 + 0.85
        u = angle.cos() * 0.8 / scale
        v = angle.sin() * 0.8 / scale
        dx, dy = torch.rand(2, 48) * 0.13 - 0.065
        mat = torch.stack([u, -v, dx, v, u, dy], 1).view(-1, 2, 3)
        grid = nn.functional.affine_grid(mat, (48, 3, 64, 64), align_corners=False)
        z = nn.functional.grid_sample(
            data, grid, padding_mode="border", align_corners=False
        )
        pred = net(z)[:, 0]
        loss = (pred - (scale - 1) * 5).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def sizes(net, im, row, radius):
    data = tensor(crops(im, row, radius, wide=True))
    angle = torch.arange(12) * np.pi / 6
    u = angle.cos() * 0.8
    v = angle.sin() * 0.8
    t = u * 0
    mat = torch.stack([u, -v, t, v, u, t], 1).view(-1, 2, 3)
    grid = nn.functional.affine_grid(mat, (12, 3, 64, 64), align_corners=False)
    z = nn.functional.grid_sample(
        data.repeat(12, 1, 1, 1),
        grid.repeat_interleave(len(data), 0),
        padding_mode="border",
        align_corners=False,
    )
    return (1 + net(z).view(12, -1) / 5).mean(0).numpy()


@torch.no_grad()
def types(net, im, row, radius):
    data = tensor(crops(im, row, radius))
    z = torch.stack(
        [net(data[:, :, i : i + 40, j : j + 40]) for i in [0, 4, 8] for j in [0, 4, 8]]
    )
    return z.mean(0).argmax(1).numpy()


def agrees(labels, expected):
    return np.array_equal(np.bincount(labels, minlength=len(expected)), expected)


def project(vacancy, center, shape, scale):
    template = np.mean(vacancy.masks, axis=0) >= 0.5
    grid = np.float32(
        (np.indices(shape)[::-1].transpose(1, 2, 0) - center) / scale
        - vacancy.coords[0, 0]
    )
    return cv.remap(np.uint8(template), grid * 0.5, None, cv.INTER_NEAREST) > 0


@dataclass
class CropVerifier:
    identity: nn.Module
    scale: nn.Module
    limit: float
    spread: float

    @classmethod
    def learn(cls, scan, train, val, seed):
        inv = scan.inventory
        if inv is None or inv.radius < 1:
            return None
        rows = [np.column_stack(scan.detector.locate(im)) for im in train]
        features = np.stack(
            [
                appearances(im, row, inv.radius)
                for im, row in zip(train, rows, strict=True)
            ]
        )
        labels, margin = inv.net.identify(features)
        count = len(inv.net.expected)
        valid = (np.eye(count)[labels].sum(1) == inv.net.expected).all(1) & (
            margin > inv.net.limit
        )
        if not valid.any():
            return None

        def samples(wide):
            return tensor(
                np.vstack(
                    [
                        crops(im, row, inv.radius, wide=wide)
                        for im, row, ok in zip(train, rows, valid, strict=True)
                        if ok
                    ]
                )
            )

        with torch.random.fork_rng(devices=[]):
            identity = fit_types(samples(False), labels[valid], count, seed)
            scale = fit_scale(samples(True), seed)
        held = [np.column_stack(scan.detector.locate(im)) for im in val]
        values = np.stack(
            [
                sizes(scale, im, row, inv.radius)
                for split, positions in ((train, rows), (val, held))
                for im, row in zip(split, positions, strict=True)
            ]
        )
        return cls(identity, scale, float(values.max()), float(values.std()))


@dataclass
class RegionScale:
    prior: RegionDamage
    verifier: CropVerifier | None

    @property
    def scan(self):
        return self.prior.scan

    @classmethod
    def learn(cls, train, val, seed=42):
        prior = RegionDamage.learn(train, val, seed)
        return cls(prior, CropVerifier.learn(prior.scan, train, val, seed))

    def masks(self, image):
        result = self.prior.masks(image)
        before = result["full"]
        output = dict.fromkeys(
            ("prior", "identity", "fixed", "scaled", "joined"), before
        )
        if self.verifier is None:
            return output
        scan = self.scan
        inv = scan.inventory
        row = np.column_stack(scan.detector.locate(image))
        xy = row[:-1, :2].astype(int)
        if not inv.region[xy[:, 1], xy[:, 0]].all() or row[:-1, 2].min() <= 0:
            return output
        if result["supported"].any():
            base = scan.base.masks(image, row)["path"]
            event = inv.predict(image, row)
            if base.any() or (event is not None and np.array_equal(event[0], before)):
                labels = types(self.verifier.identity, image, row, inv.radius)
                if agrees(labels, inv.net.expected):
                    remaining = before & ~base if base.any() else np.zeros_like(before)
                    if not remaining.any():
                        remaining = self.prior.fallback(image, remaining)["joined"]
                    output["identity"] = remaining
        output["joined"] = output["identity"]
        values = sizes(self.verifier.scale, image, row, inv.radius)
        index = values.argmax()
        if values[index] > self.verifier.limit + 2 * self.verifier.spread:
            center = row[index, :2]
            output["fixed"] = project(inv.vacancy, center, before.shape, 1.0)
            output["scaled"] = project(
                inv.vacancy, center, before.shape, values[index] / self.verifier.limit
            )
            output["joined"] = output["scaled"]
        return output

    def predict(self, image):
        return self.masks(image)["joined"]
