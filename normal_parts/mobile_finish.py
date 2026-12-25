"""Learn to relocalize surface changes on textured extensions of moving parts."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .discontinuity import SurfaceNet


def corrupt(tile, rng, mode):
    im = tile[:, :, :3]
    mask = tile[:, :, 3].copy()
    if mode == 0 or mask.sum() < 50:
        return im, np.zeros_like(mask, "f")
    y, x = np.where(mask)
    p = rng.integers(len(y))
    grid = np.zeros_like(mask)
    x0, y0 = int(x[p]), int(y[p])
    angle = rng.uniform(0, 180)
    cv.ellipse(
        grid,
        (x0, y0),
        (int(rng.integers(10, 55)), int(rng.integers(9, 43))),
        angle,
        0,
        360,
        1,
        -1,
    )
    m = grid * mask
    if mode in [1, 2]:
        # natural texture persists at low and high exposure
        out = im * rng.uniform(0.15, 0.55) + rng.uniform(-20, 55) + rng.normal(0, 4, 3)
    elif mode == 3:
        out = im * rng.uniform(0.05, 0.4) + rng.uniform(145, 239) + rng.normal(0, 12, 3)
    else:
        out = im * rng.uniform(0.25, 0.95) + rng.uniform(-60, 100, 3)
    alpha = cv.GaussianBlur(m.astype("f"), (7, 7), rng.uniform(0.5, 1.8))[:, :, None]
    return np.uint8(
        (im * (1 - alpha) + out.clip(0, 255) * alpha).clip(0, 255)
    ), m.astype("f")


def train(images, masks, seed, steps=1050):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SurfaceNet(3).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    points = [np.column_stack(np.where(x)) for x in masks]
    n = 80
    for step in range(steps):
        if step == int(0.8 * steps):
            opt.param_groups[0]["lr"] = 0.0006
        batch = []
        for j, (i, y, x) in enumerate(
            rng.integers(
                [len(images), images.shape[1] - n, images.shape[2] - n], size=(18, 3)
            )
        ):
            if j % 3 and len(points[i]):
                y, x = (
                    points[i][rng.integers(len(points[i]))]
                    - rng.integers(15, n - 15, 2)
                ).clip(0, [images.shape[1] - n, images.shape[2] - n])
            batch.append(
                corrupt(
                    np.dstack(
                        [
                            images[i, y : y + n, x : x + n],
                            masks[i, y : y + n, x : x + n],
                        ]
                    ),
                    rng,
                    0 if j % 3 == 0 else (j % 4 + 1),
                )
            )
        x, y = map(np.stack, zip(*batch))
        out = model(torch.from_numpy(x))
        target = F.avg_pool2d(torch.from_numpy(y), 2)
        loss = F.binary_cross_entropy_with_logits(
            out, target, pos_weight=torch.tensor(3.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    return model.eval()


class MobileFinish:
    @classmethod
    def learn(cls, images, masks, interior, validation, seed):
        if min(interior.shape) <= 80 or not masks.any() or not interior.any():
            return None
        self = cls()
        self.net = train(images, masks, seed)
        self.interior = interior
        self.limit = max(self.score(im)[0] for im in validation)
        return self

    def score(self, im):
        values = self.net.raw(im)
        valid = (
            cv.resize(
                self.interior.astype("uint8"),
                values.shape[::-1],
                interpolation=cv.INTER_NEAREST,
            )
            > 0
        )
        values = np.where(valid, values, 0)
        # Compare local confidence so a long, weak edge cannot dominate by area.
        confidence = cv.blur(values.clip(0), (9, 9))
        confidence[values <= 0] = 0
        peak = np.unravel_index(confidence.argmax(), confidence.shape)
        _, labels = cv.connectedComponents(np.uint8(values > 0))
        component = (labels == labels[peak]) & (values > 0)
        return float(confidence[peak]), cv.resize(
            component.astype("f"), im.shape[1::-1]
        ) > 0.5

    def refine(self, im):
        score, mask = self.score(im)
        return mask if score > self.limit else None
