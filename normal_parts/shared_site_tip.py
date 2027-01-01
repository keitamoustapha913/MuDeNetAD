"""Learn localized changes to an extension relative to its recurring body."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import grid_extension as ext
from .grid_fragment import normal_grid
from .live_grid import shrink


def distort(x):
    n, _, h, w = x.shape
    row, col = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    cut = torch.rand(n, 1, 1) * (w - 7) + 1
    amount = (torch.rand(n, 1, 1) * 0.85 + 0.22) * torch.sign(torch.randn(n, 1, 1))
    dy = amount * (col - cut).clamp_min(0)
    grid = torch.stack(
        [2 * col.expand_as(dy) / (w - 1) - 1, 2 * (row - dy) / (h - 1) - 1], -1
    )
    bent = F.grid_sample(x, grid, align_corners=True)
    clear = (col >= cut) & (abs(row - h // 2) <= h // 5)
    clipped = x * (~clear)[:, None]
    label = torch.arange(n) % 3
    altered = torch.where((label == 1)[:, None, None, None], clipped, bent)
    altered[label == 0] = x[label == 0]
    visible = (x[:, 0] > 0.24) & (x[:, 1] > 0.22)
    axis = abs(row - h // 2) <= 3
    source = visible & axis & (col >= cut) & (col < w - 4)
    shifted = (
        F.grid_sample(source.float()[:, None], grid, align_corners=True)[:, 0] > 0.3
    )
    mask = source | (shifted & (label == 2)[:, None, None])
    mask[label == 0] = False
    return altered, label, mask


@torch.random.fork_rng(devices=[])
def fit(crops, seed):
    torch.manual_seed(seed)
    x = torch.from_numpy(ext.features(crops))
    n, c, h, w = x.shape
    net = nn.Sequential(
        nn.Flatten(),
        nn.Linear(c * h * w, 128),
        nn.SiLU(),
        nn.Linear(128, 96),
        nn.SiLU(),
        nn.Linear(96, h * w + 3),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(900):
        a, y, mask = distort(x[torch.randint(n, (96,))])
        logits = net(a)
        loss = F.cross_entropy(logits[:, :3], y) + F.binary_cross_entropy_with_logits(
            logits[:, 3:], mask.flatten(1).float(), pos_weight=torch.tensor(5.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


class Tip:
    @classmethod
    def learn(cls, train, valid, seed):
        normal = np.stack([shrink(im) for im in train])
        grid = normal_grid(normal)
        if grid is None:
            return None
        axes, _, model = grid
        geo = ext.geometry(model)
        if geo is None:
            return None
        crops, rows = ext.samples(normal, axes, geo)
        if not rows:
            return None
        obj = cls()
        obj.axes = axes
        obj.geo = geo
        obj.net = fit(crops[:, 0], seed)
        obj.legacy = ext.train_detector(crops[:, 0], seed)
        obj.limit = np.max([obj.rank([shrink(im)])[0] for im in valid], 0)
        return obj

    @torch.no_grad()
    def rank(self, images):
        crops, rows = ext.samples(images, self.axes, self.geo)
        if not rows:
            return [-100.0] * 3, []
        x = torch.from_numpy(ext.features(crops[:, 0]))
        z = self.net(x)
        confidence = (z[:, 1:3].amax(1) - z[:, 0]).numpy()
        logits = self.legacy(x)
        old = (logits[:, 1:].amax(1) - logits[:, 0]).numpy()
        forward = ext.strength(crops[:, 0])
        reverse = ext.strength(crops[:, 1])
        valid = np.array(
            [v[1] > 0.9 and (v[1] > 0.97 or r < 0.9) for v, r in zip(rows, reverse)]
        )
        scores = np.stack(
            [
                confidence,
                confidence + 20 * (0.87 - forward),
                old + 20 * (0.87 - forward),
            ]
        )
        scores[:, ~valid] = -100
        out = []
        for i in scores.argmax(1):
            out.append(
                (
                    crops[i, 0],
                    rows[i][2],
                    z[i, 3:].sigmoid().reshape(x.shape[-2:]).numpy(),
                )
            )
        return scores.max(1), out

    def options(self, im):
        peaks, items = self.rank([shrink(im)])
        for i, (crop, M, pred) in enumerate(items):
            if peaks[i] <= max(0, self.limit[i]):
                continue
            maps = ext.masks_for(crop, M, im.shape[:2])
            prob = cv.warpAffine(pred, 2 * M, im.shape[1::-1])
            for j, mask in enumerate([*maps, prob > 0.25, prob > 0.5, prob > 0.75]):
                if mask.any():
                    yield (
                        f"{i}_{j}",
                        (round(float(peaks[i] - max(0, self.limit[i])), 4), mask),
                    )


def choose(prior, options):
    if "2_4" not in options or "2_0" not in options:
        return None
    size = options["2_4"][1]
    ref = options["2_0"][1]
    if prior:
        # Keep large inventory warnings. Both classifiers must strongly favor
        # a partial extension before replacing a smaller warning.
        joint = min(options["2_4"][0], options.get("1_4", (0, 0))[0])
        if joint < 10 or not size < prior <= 4 * ref:
            return None
    if size < ref / 4 or (size < ref / 2 and options["2_4"][0] < 1):
        return None
    return "2_5" if size > ref * 1.5 and "2_5" in options else "2_4"


class TipReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_cells import discover
        from .shared_pose import PoseReview

        prior = PoseReview.learn(train, valid, seed)
        model = Tip.learn(train, valid, seed) if discover(train) is not None else None
        return cls(prior, model)

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None:
            return prior
        options = dict(self.model.options(image))
        key = choose(
            int(prior.sum()),
            {k: (score, mask.sum()) for k, (score, mask) in options.items()},
        )
        return prior if key is None else options[key][1]
