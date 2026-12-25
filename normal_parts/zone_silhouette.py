"""Learn where normal component silhouettes would continue after a break or bend."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .zone_context import ShapeNet
from .zone_surface import components, views, windows


def silhouette(im, bg):
    """Retain faint extensions separately from high-contrast material."""
    diff = cv.subtract(im, bg).max(-1)
    return np.uint8(np.stack([diff > 35, diff > 90, diff > 155], -1)) * 255


def examples(train, reg):
    body, tiles = components(train, reg)
    bg = np.median(tiles[:: max(1, len(tiles) // 62)], axis=0).astype("uint8")
    items = []
    for im, b, _, _ in body:
        a = silhouette(im, b)
        n, labels, s, centers = cv.connectedComponentsWithStats(
            np.uint8(a[:, :, 0] > 0)
        )
        if n < 2:
            continue
        j = 1 + s[1:, -1].argmax()
        items.append((a, labels == j, centers[j]))
    return items, np.stack([silhouette(t, bg) for t in tiles]), bg


def deform(row, mode, rng):
    """Remove a section or move it around the cut. Supervise both affected regions."""
    im, m, c = row
    out = im.copy()
    target = np.zeros(m.shape, "f")
    if mode == 0:
        return out, target
    y, x = np.nonzero(m)
    xy = np.column_stack([x, y]) - c
    axis = np.linalg.eigh(xy.T @ xy)[1][:, -1]
    z = xy @ axis
    if (z**3).mean() < 0:
        axis = -axis
        z = -z
    side = -1 if mode in [4, 5, 9] else 1
    t = rng.uniform(-0.45, 0.84) * max(z * side)
    if mode in [2, 3, 6, 7, 8]:
        t = rng.uniform(0.29, 0.83) * max(z)
    cut = z * side > t
    target[y[cut], x[cut]] = 1
    out[target > 0] = 0
    if mode in [6, 7, 8]:
        pivot = tuple(c + axis * t)
        mat = cv.getRotationMatrix2D(
            pivot, rng.choice([-1, 1]) * rng.uniform(18, 107), 1
        )
        shifted = cv.warpAffine(im * target[..., None], mat, (112, 112))
        out = np.maximum(out, np.uint8(shifted > 100) * 255)
        target = np.maximum(target, shifted[:, :, 0] / 255)
    return out, target


def train_thin(body, tiles, seed, steps=1450):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ShapeNet().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for step in range(steps):
        if step == int(0.8 * steps):
            opt.param_groups[0]["lr"] = 0.0006
        batch = []
        for j, mode in zip(
            rng.integers(len(body), size=10), [1, 2, 2, 3, 4, 5, 6, 7, 8, 9]
        ):
            im, m = deform(body[j], mode, rng)
            dx, dy = rng.integers(-23, 24, 2)
            mat = np.float32([[1, 0, dx], [0, 1, dy]])
            crop = cv.warpAffine(im, mat, (112, 112))
            y = cv.warpAffine(m, mat, (112, 112))
            batch.append((crop, y))
        for _ in range(4):
            batch.append(
                (
                    tiles[rng.integers(len(tiles)), rng.integers(tiles.shape[1])],
                    np.zeros((112, 112), "f"),
                )
            )
        x, y = map(np.stack, zip(*batch))
        target = F.avg_pool2d(torch.from_numpy(y), 2)
        # Expand small targets at the resolution of the output grid.
        soft = F.max_pool2d(target[:, None], 3, stride=1, padding=1)[:, 0]
        pred = model(torch.from_numpy(x))
        mass = soft.sum((1, 2), keepdim=True)
        # Limit the contribution of any one large region.
        positive = (600 / mass.clip(20)).clip(2, 20)
        bce = F.binary_cross_entropy_with_logits(pred, soft, pos_weight=positive)
        p = pred[:10].sigmoid()
        dice = (
            1
            - (
                (2 * (p * soft[:10]).sum((1, 2)) + 1)
                / ((p + soft[:10]).sum((1, 2)) + 1)
            ).mean()
        )
        loss = bce + 0.25 * dice
        opt.zero_grad()
        loss.backward()
        opt.step()

    return model.eval()


@torch.no_grad()
def consensus(model, masks):
    """Align predictions from reflected views before averaging their logits."""
    flips = [(), (1,), (2,), (1, 2)]
    batch = np.concatenate([np.flip(masks, axis=axes) for axes in flips])
    outputs = model(torch.from_numpy(batch)).numpy()
    return np.mean(
        [
            np.flip(row, axis=axes)
            for row, axes in zip(np.split(outputs, 4), flips, strict=True)
        ],
        axis=0,
    )


def gap_energy(values, mask):
    """Measure evidence away from the visible part to suppress uncertain edges."""
    distance = cv.distanceTransform(np.uint8(mask[:, :, 0] == 0), cv.DIST_L2, 5)
    gap = cv.resize(distance, values.shape[::-1]) > 5
    return float((np.maximum(values, 0) * gap).sum())


class ZoneSilhouette:
    @classmethod
    def learn(cls, train, validation, boxes, seed):
        self = cls()
        self.regions = windows(boxes, train[0].shape[:2])
        body, tiles, self.background = examples(train, self.regions)
        if len(body) < 16:
            return None
        self.model = train_thin(body, tiles, seed)
        self.limit = max(self.response(im)[0] for im in validation)
        return self

    def response(self, image):
        masks = silhouette(views(image, self.regions), self.background)
        values = consensus(self.model, masks)
        scores = [gap_energy(v, m) for v, m in zip(values, masks, strict=True)]
        best = int(np.argmax(scores))
        return scores[best], best, values[best]

    def predict(self, image):
        score, index, values = self.response(image)
        if score <= self.limit:
            return None
        x, y, n = self.regions[index]
        output = np.zeros(image.shape[:2], bool)
        output[y : y + n, x : x + n] = cv.resize(values, (n, n)) > 1.5
        return output if output.any() else None
