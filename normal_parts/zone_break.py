"""Learn the direction and missing pixels of a break in a repeated component."""

import cv2 as cv
import numpy as np
import torch

from .zone_context import ShapeNet
from .zone_contrast import separate
from .zone_fragment import samples, truncate
from .zone_surface import views


def transform(c, axis):
    u = axis / np.linalg.norm(axis)
    R = np.stack([u, [-u[1], u[0]]])
    return np.column_stack([R, [32, 56] - R @ c])


def example(item, rng, side):
    """Use a noisy direction to align the visible piece and its hidden target."""
    mask, pts, _, along, _ = item
    z = truncate(item, rng, side)
    t = side * along
    target = mask.any(2) & ~z.any(2)
    if side < 0:
        target &= mask[:, :, 0] > 0
    c = np.argwhere(z[:, :, 0] > 0)[:, ::-1].mean(0)
    axis = (pts - pts.mean(0)).T @ t
    R = cv.getRotationMatrix2D((0, 0), rng.normal(0, 8), 1)[:, :2]
    mat = transform(c, R @ axis)
    im = cv.warpAffine(z, mat, (112, 112))
    y = cv.warpAffine(target.astype("f"), mat, (112, 112))
    return np.uint8(np.dstack([im, im.sum(2)]) * 255), y


def fit(items, seed, steps=800):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = ShapeNet().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for step in range(steps):
        if step == int(0.8 * steps):
            opt.param_groups[0]["lr"] = 0.0006
        batch = [
            example(items[k], rng, 1 if j % 2 else -1)
            for j, k in enumerate(rng.integers(len(items), size=10))
        ]
        x, y = map(np.stack, zip(*batch))
        pred = net(torch.from_numpy(x))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            pred,
            torch.nn.functional.avg_pool2d(torch.from_numpy(y), 2),
            pos_weight=torch.tensor(3.0),
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def complete(net, z, c, axis):
    """Average predictions after mapping five nearby orientations back to the tile."""
    mats = [
        transform(c, cv.getRotationMatrix2D((0, 0), a, 1)[:, :2] @ axis)
        for a in (-8, -4, 0, 4, 8)
    ]
    ims = np.stack([cv.warpAffine(z, mat, (112, 112)) for mat in mats])
    inp = np.uint8(np.concatenate([ims, ims.sum(3, keepdims=True)], 3) * 255)
    scores = net(torch.from_numpy(inp)).sigmoid().numpy()
    out = []
    for mat, s in zip(mats, scores):
        back = cv.invertAffineTransform(mat)
        back[:, 2] += 32
        out.append(cv.warpAffine(cv.resize(s, (112, 112)), back, (176, 176)))
    return np.mean(out, 0)


def profile(z, c, axis):
    mat = transform(c, axis)
    mat[1, 2] -= 24
    m = cv.warpAffine(z[:, :, 0], mat, (64, 64))
    return cv.resize(m, (16, 16), interpolation=cv.INTER_AREA).ravel()


def direction(items, seed):
    """Rank the true direction of a synthetic cut against its reverse."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x = []
    for i in range(2200):
        item = items[rng.integers(len(items))]
        _, pts, _, along, _ = item
        side = rng.choice([-1, 1])
        z = truncate(item, rng, side)
        axis = (pts - pts.mean(0)).T @ (along * side)
        axis = cv.getRotationMatrix2D((0, 0), rng.normal(0, 9), 1)[:, :2] @ axis
        c = np.argwhere(z[:, :, 0] > 0)[:, ::-1].mean(0)
        x.extend([profile(z, c, axis), profile(z, c, -axis)])
    x = torch.from_numpy(np.stack(x))
    net = torch.nn.Sequential(
        torch.nn.Linear(256, 48), torch.nn.SiLU(), torch.nn.Linear(48, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(300):
        idx = torch.randint(len(x) // 2, (96,)) * 2
        y = net(x[idx]) - net(x[idx + 1])
        loss = torch.nn.functional.softplus(-y).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def sign(net, z, c, axis):
    x = np.stack([profile(z, c, axis), profile(z, c, -axis)])
    a, b = net(torch.from_numpy(x)).detach().numpy().ravel()
    return float(a - b)


class ZoneBreak:
    @classmethod
    def learn(cls, contrast, images, seed):
        items = samples(contrast, images)
        if len(items) < 16:
            return None
        self = cls()
        self.contrast = contrast
        self.net = fit(items, seed)
        self.direction = direction(items, seed)
        return self

    def refine(self, im, mask):
        if not mask.any():
            return mask
        model = self.contrast
        row = views(im, model.regions)
        masks = [
            separate(r, b, model.channels)
            for r, b in zip(row, model.background, strict=True)
        ]
        j = np.argmin([z[:, :, 0].sum() for z in masks])
        z = masks[j]
        if not z[:, :, 0].any():
            return mask
        x, y, n = model.regions[j]
        c = np.argwhere(z[:, :, 0] > 0)[:, ::-1].mean(0)
        axis = (np.argwhere(mask)[:, ::-1].mean(0) - [x, y]) * 112 / n - c
        if not 1 < np.linalg.norm(axis) < 112:
            return mask
        # Change the inferred direction only with a fourfold preference.
        if sign(self.direction, z, c, axis) < -np.log(4):
            axis = -axis
        pred = complete(self.net, z, c, axis)
        mat = np.float32(
            [[n / 112, 0, x - 32 * n / 112], [0, n / 112, y - 32 * n / 112]]
        )
        support = cv.warpAffine(pred, mat, im.shape[1::-1])
        # Retain low-confidence pixels only where the template corroborates them.
        result = (support > 0.3) | (mask & (support > 0.1))
        return result if result.any() else mask
