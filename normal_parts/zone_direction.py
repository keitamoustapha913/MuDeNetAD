"""Learn the sign of a component axis from its central appearance."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .zone_contrast import separate
from .zone_extension import frame
from .zone_surface import views


def crops(model, image, minimum=0.65):
    """Estimate the axis locally, then read the whole component across boundaries."""
    for tile, background, (x, y, size) in zip(
        views(image, model.regions), model.background, model.regions, strict=True
    ):
        observed = separate(tile, background, model.channels)
        if not minimum * model.mass < observed[:, :, 0].sum() < 1.08 * model.mass:
            continue
        mat = frame(observed)
        if mat is None:
            continue
        mat[:, 2] += [30, 8]
        mat[:, :2] *= 112 / size
        mat[:, 2] -= mat[:, :2] @ [x, y]
        yield cv.warpAffine(image, mat, (112, 80)), mat


def collect(model, images):
    """Use narrow, continuous faint material as a direction pseudo-label."""
    rows = []
    hi, lo, span = model.channels
    for image in images[::3]:
        for tile, _ in crops(model, image):
            strip = tile[32:49, 65:94]
            delta = strip[:, :, hi].astype("f") - strip[:, :, lo]
            faint = (delta > span * 0.15) & (delta < span * 0.53)
            if (
                faint.sum() > 42
                and faint.any(0).sum() >= 24
                and np.nonzero(faint)[0].std() < 4
            ):
                rows.append(tile[20:61, 14:67])
    return rows


def inputs(rows):
    return torch.from_numpy(np.stack(rows)).permute(0, 3, 1, 2).float() / 128 - 1


def fit(data, seed, steps=240):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(3, 12, 5, 2, 2),
        nn.BatchNorm2d(12),
        nn.SiLU(),
        nn.Conv2d(12, 20, 3, 2, 1),
        nn.BatchNorm2d(20),
        nn.SiLU(),
        nn.Conv2d(20, 24, 3, 2, 1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(24 * 6 * 7, 1),
    )
    x = inputs(data)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for j in range(steps):
        b = x[torch.randint(len(x), (32,))]
        if j % 2:
            b = b.flip(2)
        b = torch.roll(b, (int(rng.integers(-2, 3)), int(rng.integers(-2, 3))), (2, 3))
        v = net(torch.cat([b, b.flip((2, 3))])).view(2, -1)
        loss = nn.functional.softplus(v[1] - v[0]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def orient(sign, tiles):
    x = inputs([t[20:61, 14:67] for t in tiles])
    a = sign(torch.cat([x, x.flip((2, 3)), x.flip(2), x.flip(3)])).view(4, -1)
    return (a[0] - a[1] + a[2] - a[3]).numpy() / 2


@torch.no_grad()
def response(extension, sign, image):
    items = list(crops(extension.contrast, image))
    if not items:
        return 0.0, np.zeros(image.shape[:2], bool)
    directions = orient(sign, [tile for tile, _ in items])
    batch = []
    for (_, mat), direction in zip(items, directions, strict=True):
        mat[:, 2] -= [40, 40]
        if direction < 0:
            mat *= -1
        mat[:, 2] += [10, 32]
        batch.append(cv.warpAffine(image, mat, (80, 64)))
    logits = extension.net(torch.from_numpy(np.stack(batch))).numpy()
    scores = logits.clip(0).sum((1, 2))
    # Abstain when the pairwise ranking gives less than 19:1 odds.
    # This is a margin on the training logits, not calibrated confidence.
    scores[np.abs(directions) < np.log(19)] = 0
    i = scores.argmax()
    if scores[i] <= 0:
        return 0.0, np.zeros(image.shape[:2], bool)
    values = cv.warpAffine(
        cv.resize(logits[i], (80, 64)),
        cv.invertAffineTransform(items[i][1]),
        image.shape[1::-1],
        borderValue=-12,
    )
    return float(scores[i]), values > 0


class ZoneDirection:
    @classmethod
    def learn(cls, extension, train, validation, seed):
        if extension is None or not len(validation):
            return None
        rows = collect(extension.contrast, train)
        if len(rows) < 16:
            return None
        self = cls()
        self.extension = extension
        self.sign = fit(rows, seed)
        scores = [response(extension, self.sign, im)[0] for im in validation]
        self.limit = float(max(scores) + 3 * np.std(scores))
        return self

    def refine(self, image, mask, events):
        if events and events != ["zone_silhouette"]:
            return mask, events
        score, candidate = response(self.extension, self.sign, image)
        if not candidate.any():
            return mask, events
        if not events:
            if score > self.limit:
                return candidate, ["zone_direction"]
        elif (mask & candidate).sum() > 0.5 * candidate.sum():
            # Keep the silhouette where the directed prediction supports it.
            support = cv.dilate(np.uint8(candidate), np.ones((3, 3), "uint8"))
            return mask & (support > 0), events
        return mask, events
