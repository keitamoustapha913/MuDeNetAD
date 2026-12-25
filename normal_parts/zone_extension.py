"""Learn breaks and bends in a component frame estimated from normal material."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .zone_context import ShapeNet
from .zone_contrast import separate
from .zone_surface import views


def frame(observed):
    """Align the high-contrast material and face its faint extension forward."""
    y, x = np.nonzero(observed[:, :, 0])
    if len(x) < 3:
        return None
    points = np.column_stack([x, y])
    center = points.mean(0)
    offset = points - center
    axis = np.linalg.eigh(offset.T @ offset)[1][:, -1]
    y, x = np.nonzero(observed[:, :, 1])
    if ((np.column_stack([x, y]) - center) @ axis).sum() < 0:
        axis = -axis
    basis = np.stack([axis, axis[::-1] * [-1, 1]])
    return np.column_stack([basis, [10, 32] - basis @ center])


def align(model, im):
    items = []
    for j, (row, bg) in enumerate(
        zip(views(im, model.regions), model.background, strict=True)
    ):
        observed = separate(row, bg, model.channels)
        if not 0.65 * model.mass < observed[:, :, 0].sum() < 1.08 * model.mass:
            continue
        mat = frame(observed)
        if mat is not None:
            tile = cv.warpAffine(row, mat, (80, 64))
            obs = cv.warpAffine(observed, mat, (80, 64))
            items.append((j, mat, tile, obs))
    return items


def examples(model, images):
    """Select visible extensions using the typical reach of both materials."""
    normals = []
    limits = []
    weak = []
    for image in images[::2]:
        for _, _, tile, obs in align(model, image):
            x = np.nonzero(obs[:, :, 0] > 0.5)[1]
            if not len(x):
                continue
            normals.append(tile)
            limits.append(x.max())
            weak.append((obs[:, :, 1] > 0.3) & (obs[:, :, 0] < 0.3))
    if not normals:
        return [], []
    start = int(np.median(limits)) + 1
    candidates = []
    for tile, mask in zip(normals, weak, strict=True):
        mask[:, :start] = False
        y, x = np.nonzero(mask)
        if len(x):
            candidates.append((tile, mask, x.max() - start + 1, len(x), y.std()))
    if not candidates:
        return normals, []
    reach = np.median([item[2] for item in candidates])
    mass = np.median([item[3] for item in candidates])
    clean = [
        (tile, mask)
        for tile, mask, length, area, spread in candidates
        if 0.95 * reach <= length <= 1.35 * reach
        and area >= 0.55 * mass
        and spread < reach / 8
    ]
    return normals, clean


def synth(row, rng, bend):
    """Replace a tail with nearby background and optionally rotate it back in."""
    im, m = row
    y, x = np.nonzero(m)
    cut = rng.uniform(x.min(), x.max() - 0.2 * np.ptp(x))
    mask = np.uint8(m & (np.arange(im.shape[1]) > cut))
    near = np.abs(x - cut) < 2
    pivot = (float(cut), float(np.mean(y[near])) if near.any() else float(y.mean()))
    soft = cv.dilate(mask, np.ones((3, 3), "uint8"))
    alpha = cv.GaussianBlur(soft.astype("f"), (5, 5), 0.7)[:, :, None]
    fill = np.roll(im, int(rng.choice([-1, 1]) * rng.integers(6, 14)), axis=0)
    out = im * (1 - alpha) + fill * alpha
    target = mask.astype("f")
    if bend:
        t = cv.getRotationMatrix2D(pivot, rng.choice([-1, 1]) * rng.uniform(13, 100), 1)
        size = mask.shape[::-1]
        a = cv.warpAffine(alpha, t, size)[:, :, None]
        out = out * (1 - a) + cv.warpAffine(im, t, size) * a
        target = np.maximum(target, cv.warpAffine(target, t, size))
    return np.uint8(out), cv.dilate(
        target, cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))
    )


def fit(data, seed, steps=1100):
    normals, clean = data
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ShapeNet().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for step in range(steps):
        if step == int(0.8 * steps):
            opt.param_groups[0]["lr"] = 0.0006
        batch = [
            synth(clean[k], rng, i < 8)
            for i, k in enumerate(rng.integers(len(clean), size=11))
        ]
        batch.extend(
            (normals[k], np.zeros((64, 80), "f"))
            for k in rng.integers(len(normals), size=8)
        )
        x, y = map(np.stack, zip(*batch))
        target = F.avg_pool2d(torch.from_numpy(y), 2)
        pred = model(torch.from_numpy(x))
        loss = F.binary_cross_entropy_with_logits(
            pred, target, pos_weight=torch.tensor(5.0)
        )
        p = pred[:11].sigmoid()
        loss += 0.4 * (
            1
            - (
                (2 * (p * target[:11]).sum((1, 2)) + 1)
                / ((p + target[:11]).sum((1, 2)) + 1)
            ).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def response(model, net, im):
    items = align(model, im)
    if not items:
        return 0, np.zeros(im.shape[:2], bool)
    x = np.stack([a[2] for a in items])
    v = net(torch.from_numpy(x)).numpy()
    scores = v.clip(0).sum((1, 2))
    i = scores.argmax()
    j, mat, _, _ = items[i]
    x, y, n = model.regions[j]
    mask = np.zeros(im.shape[:2], bool)
    m = cv.warpAffine(
        cv.resize(v[i], (80, 64)),
        cv.invertAffineTransform(mat),
        (112, 112),
        borderValue=-10,
    )
    mask[y : y + n, x : x + n] = cv.resize(m, (n, n)) > 0
    return float(scores[i]), mask


class ZoneExtension:
    @classmethod
    def learn(cls, contrast, train, validation, seed):
        data = examples(contrast, train)
        if len(data[1]) < 16:
            return None
        self = cls()
        self.contrast = contrast
        self.net = fit(data, seed)
        scores = [response(contrast, self.net, im)[0] for im in validation]
        self.limit = max(scores) + np.std(scores)
        return self

    def predict(self, image):
        score, mask = response(self.contrast, self.net, image)
        return mask if score > self.limit and mask.any() else None
