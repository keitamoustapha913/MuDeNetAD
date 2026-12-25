"""Learn local damage within repeated regions from edits of normal components."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .discontinuity import SurfaceNet


def windows(boxes, shape):
    """Use one field of view per learned zone, at the typical zone scale."""
    height, width = shape
    side = min(
        height, width, max(1, round(np.median([max(w, h) for x, y, w, h in boxes])))
    )
    return [
        (
            int(np.clip(x + w // 2 - side // 2, 0, width - side)),
            int(np.clip(y + h // 2 - side // 2, 0, height - side)),
            side,
        )
        for x, y, w, h in boxes
    ]


def views(image, regions):
    return np.stack(
        [cv.resize(image[y : y + n, x : x + n], (112, 112)) for x, y, n in regions]
    )


def components(train, regions):
    """Separate moving foreground from the temporal median within each zone."""
    tiles = np.stack([views(im, regions) for im in train])
    bg = np.median(tiles[:: max(1, len(tiles) // 62)], axis=0).astype("uint8")
    candidates = []
    for j in range(len(regions)):
        for im in tiles[:, j]:
            delta = cv.absdiff(im, bg[j]).max(2)
            mask = np.uint8(delta > 44)
            count, labels, stats, centers = cv.connectedComponentsWithStats(mask)
            if count < 2:
                continue
            idx = stats[1:, -1].argmax() + 1
            x, y, w, h, area = stats[idx]
            if min(x, y, 112 - x - w, 112 - y - h) > 1:
                candidates.append((im, bg[j], labels == idx, centers[idx], area))
    if not candidates:
        return [], tiles
    typical = np.median([c[-1] for c in candidates])
    return [c[:-1] for c in candidates if 0.7 * typical < c[-1] < 1.35 * typical], tiles


def edit(row, mode, rng):
    """Erase an end along the measured axis, recolor a patch, or add texture."""
    im, bg, m, center = row
    out = im.copy()
    target = np.zeros(m.shape, "f")
    if mode == 0:
        return out, target
    y, x = np.nonzero(m)
    xy = np.column_stack([x, y]) - center
    axis = np.linalg.eigh(xy.T @ xy)[1][:, -1]
    z = xy @ axis * rng.choice([-1, 1])
    cut = z > rng.uniform(*np.quantile(z, [0.12, 0.97]))
    if mode in [1, 2, 3, 4]:
        target[y[cut], x[cut]] = 1
        erase = cv.dilate(target, np.ones((5, 5), "uint8")) > 0
        out[erase] = bg[erase]
    elif mode in [5, 6, 7]:
        if mode == 5:
            cut[:] = True
        if mode == 7:
            cut = np.linalg.norm(xy - xy[rng.integers(len(xy))], axis=1) < rng.uniform(
                3, 18
            )
        target[y[cut], x[cut]] = 1
        if mode != 5:
            target *= im.max(2) >= np.quantile(im[m].max(1), 0.15)
        alpha = cv.GaussianBlur(target, (5, 5), 0.7)[..., None] * rng.uniform(0.55, 1.0)
        out = np.uint8(
            im * (1 - alpha)
            + alpha * (im.mean(2)[..., None] * rng.uniform(0.05, 1.3, 3)).clip(0, 255)
        )
    else:
        angle = rng.uniform(0, 180)
        p = tuple(map(int, rng.integers(16, 96, 2)))
        size = (int(rng.integers(4, 32)), int(rng.integers(3, 15)))
        cv.fillConvexPoly(
            target, np.int32(cv.boxPoints((p, (2 * size[0], 2 * size[1]), angle))), 1
        )
        color = rng.uniform(40, 255, 3) if mode != 8 else np.median(im[m], axis=0)
        source = (color + rng.normal(0, rng.uniform(1, 70), (112, 112, 1))).clip(0, 255)
        alpha = cv.GaussianBlur(target, (7, 7), rng.uniform(0.5, 1.4))[..., None]
        out = np.uint8(im * (1 - alpha) + source * alpha)
    return out, target


def fit(body, tiles, seed, steps=1150):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SurfaceNet().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for step in range(steps):
        if step == int(0.8 * steps):
            opt.param_groups[0]["lr"] = 0.0007
        batch = [
            edit(body[k], i, rng)
            for i, k in enumerate(rng.integers(len(body), size=11))
        ]
        batch[0] = (
            tiles[rng.integers(len(tiles)), rng.integers(tiles.shape[1])],
            batch[0][1],
        )
        x, y = map(np.stack, zip(*batch))
        pred = model(torch.from_numpy(x))
        loss = F.binary_cross_entropy_with_logits(
            pred, F.avg_pool2d(torch.from_numpy(y), 2), pos_weight=torch.tensor(5.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


class ZoneSurface:
    @classmethod
    def learn(cls, train, validation, boxes, seed):
        self = cls()
        self.regions = windows(boxes, train[0].shape[:2])
        body, tiles = components(train, self.regions)
        if len(body) < 16:
            return None
        self.model = fit(body, tiles, seed)
        self.limit = max(self.response(im)[0] for im in validation)
        return self

    @torch.no_grad()
    def response(self, im):
        values = self.model(torch.from_numpy(views(im, self.regions))).numpy()
        scores = np.maximum(values, 0).sum((1, 2))
        j = scores.argmax()
        return scores[j], j, values[j]

    def predict(self, im):
        score, index, values = self.response(im)
        if score <= self.limit:
            return None
        x, y, n = self.regions[index]
        mask = np.zeros(im.shape[:2], bool)
        mask[y : y + n, x : x + n] = cv.resize(values, (n, n)) > 0.0
        return mask
