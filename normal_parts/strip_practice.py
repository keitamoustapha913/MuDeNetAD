"""Learn gaps and changed finishes by perturbing aligned normal parts."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .discontinuity import SurfaceNet
from .strip_memory import valid


def exercise(view, end, rng, kind):
    x0 = int(rng.integers(30, max(31, end - 6)))
    start = x0 - int(rng.integers(16, 49))
    crop = cv.getRectSubPix(view, (64, 48), (float(start + 31.5), 24.0))
    if not kind:
        return crop, np.zeros((48, 64), "f")
    y, x = np.mgrid[:48, :64]
    side = rng.choice([-1, 1])
    center = 24 + side * rng.uniform(6, 14) if kind == 1 else rng.uniform(19, 29)
    region = ((x + start - x0) / rng.uniform(10, 36)) ** 2 + (
        (y - center) / rng.uniform(6, 17)
    ) ** 2
    region += cv.resize(rng.standard_normal((6, 6)).astype("f"), (64, 48)) * 0.16
    region[(abs(y - 24) > 13) | (x + start > end) | (x + start < 24)] = 2
    alpha = cv.GaussianBlur(np.float32(region < 1), (5, 5), rng.uniform(0.4, 1.1))
    if kind == 1:
        fill = np.median(crop[:5] if side < 0 else crop[-5:], axis=(0, 1)) + rng.normal(
            0, 4, (48, 64, 1)
        )
    else:
        delta = cv.resize(
            rng.standard_normal((8, 20, 2)).astype("f"), (64, 48)
        ) * rng.uniform(0.5, 3)
        fill = cv.remap(
            crop,
            np.float32(x) + delta[..., 0],
            np.float32(y) + delta[..., 1],
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REFLECT,
        ).astype("f")
        fill += rng.normal(0, 14, 3) + rng.uniform(-50, 50)
    altered = crop * (1 - alpha[..., None]) + fill * alpha[..., None]
    return np.uint8(altered.clip(0, 255)), alpha


def learn(axis, examples, seed, steps=1100):
    crops = [
        (im, int(2 * n))
        for sizes, ims in examples
        if valid(axis, sizes)
        for n, im in zip(sizes, ims, strict=True)
    ]
    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = SurfaceNet().to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        for i in range(steps):
            if i == steps * 4 // 5:
                opt.param_groups[0]["lr"] = 0.0006
            batch = [
                exercise(*crops[j], rng, k % 3)
                for k, j in enumerate(rng.integers(len(crops), size=18))
            ]
            x, y = map(np.stack, zip(*batch, strict=True))
            pred = net(torch.from_numpy(x))
            loss = F.binary_cross_entropy_with_logits(
                pred, F.avg_pool2d(torch.from_numpy(y), 2), pos_weight=torch.tensor(3.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def predict(net, sizes, crops):
    result = []
    for n, im in zip(sizes, crops, strict=True):
        field = cv.resize(net.raw(im[:48, :208].copy()), (208, 48))
        field[:, :24] = -100
        field[:, int(2 * n) :] = -100
        result.append(field)
    return result


def signals(fields):
    strongest = {}
    for j, f in enumerate(fields):
        _, lab = cv.connectedComponents(np.uint8(f > 0))
        mass = np.bincount(lab.ravel(), weights=f.ravel())
        mass[0] = 0
        for kind, index, value in (
            ("mass", mass.argmax(), mass.max()),
            ("peak", lab.flat[f.argmax()], max(0, f.max())),
        ):
            if kind not in strongest or value > strongest[kind][0]:
                strongest[kind] = (float(value), j, (lab == index) & (index != 0))
    return strongest


def selected(net, limit, sizes, crops, grid, prior):
    from .surplus_views import project

    mass, j, mask = signals(predict(net, sizes, crops))["mass"]
    if mass <= limit:
        return prior
    return project(grid[j, :48, :208], np.uint8(mask), prior.shape)


class StripInspector:
    def __init__(self, prior, inventory=None, net=None, limit=None):
        self.prior = prior
        self.route = prior.route
        self.inventory = inventory
        self.net = net
        self.limit = limit

    @classmethod
    def learn(cls, train, val, seed):
        from .motif_gap import GapReview
        from .spatial_tip import find_stage
        from .strip_memory import extract
        from .texture_inspector import TextureInspector

        prior = GapReview.learn(train, val, seed)
        if prior.route != "mobile":
            return cls(prior)
        stage = find_stage(prior, TextureInspector)
        if stage is None or stage.texture is None:
            return cls(prior)
        inventory = stage.texture.inventory
        axis = inventory.axis

        def views(group):
            return [
                extract(axis, im, np.column_stack(inventory.detector.locate(im)))[:2]
                for im in group
            ]

        tr = views(train)
        if not any(valid(axis, s) for s, _ in tr):
            return cls(prior)
        net = learn(axis, tr, seed)
        limit = max(
            signals(predict(net, s, c))["mass"][0]
            for s, c in tr + views(val)
            if valid(axis, s)
        )
        return cls(prior, inventory, net, limit)

    def predict(self, image):
        from .strip_memory import extract

        prior = self.prior.predict(image)
        if self.net is None or prior.any():
            return prior
        axis = self.inventory.axis
        sizes, crops, grid = extract(
            axis, image, np.column_stack(self.inventory.detector.locate(image))
        )
        if not valid(axis, sizes):
            return prior
        return selected(self.net, self.limit, sizes, crops, grid, prior)
