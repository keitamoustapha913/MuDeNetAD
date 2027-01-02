"""Learn local surface changes on aligned parts using healthy examples."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_part_rows import pair

SIZE = 48


def crops(image, x, predict, k, axis, size=SIZE):
    regions = pair(predict(image), x, k, axis)
    grid = (np.arange(size, dtype="f") + 0.5) / size - 0.5
    xy = np.stack(np.meshgrid(grid, grid), -1)
    result = []
    for j, (_, center, basis, extent) in enumerate(regions):
        direction = basis.copy()
        if j:
            direction[:, 0] *= -1
        matrix = direction @ np.diag(extent * 2)
        points = xy @ matrix.T + 2 * center + 0.5
        patch = cv.remap(image, points.astype("f"), None, cv.INTER_LINEAR)
        transform = np.column_stack(
            [matrix / size, 2 * center + 0.5 - matrix @ np.full(2, 0.5 - 0.5 / size)]
        )
        result.append((patch, transform))
    return result


def desc(b, n=7):
    out = []
    y, x = np.indices((SIZE, SIZE), dtype="f")
    for im in b:
        p = im.astype("f") / 255
        m = cv.blur(p, (n, n))
        s = np.sqrt(np.maximum(0, cv.blur(p * p, (n, n)) - m * m))
        out.append(np.dstack([m, s, x / SIZE, y / SIZE]))
    return np.array(out).reshape(len(b), -1, 8)


@torch.random.fork_rng(devices=[])
def model(data, seed, *, flat=False):
    torch.manual_seed(seed)
    x = torch.from_numpy(data.reshape(-1, 8))
    mu = x.mean(0)
    sd = x.std(0).clamp_min(0.05)
    x = (x - mu) / sd
    net = nn.Sequential(
        nn.Linear(8, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for j in range(1100):
        a = x[torch.randint(len(x), (1024,))]
        b = a + torch.randn_like(a) * torch.rand((len(a), 1))
        b[::2, 6:] = a[torch.randperm(len(a))[::2], 6:]
        z = net(torch.cat([a, b])).flatten()
        loss = (
            nn.functional.softplus(z[: len(a)]).mean()
            + nn.functional.softplus(-z[len(a) :]).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def predict(x):
        result = net((torch.from_numpy(x) - mu) / sd).numpy()
        return result[..., 0] if flat else result.reshape(-1, SIZE, SIZE)

    return predict


def detect(scores, cut):
    result = np.zeros_like(scores, dtype=bool)
    for i, score in enumerate(scores):
        if score.max() <= cut:
            continue
        _, labels = cv.connectedComponents((score > 0).astype("B"))
        ids = np.unique(labels[score > cut])
        result[i] = np.isin(labels, ids[ids > 0])
    return result


def render(shape, views, masks):
    out = np.zeros(shape, "B")
    for (_, matrix), mask in zip(views, masks, strict=True):
        out |= cv.warpAffine(
            mask.astype("B"), matrix, shape[::-1], flags=cv.INTER_NEAREST
        )
    return out > 0


def fields(patches, predict):
    signals = predict(desc(patches))
    return np.stack([cv.blur(z, (3, 3)) for z in signals]), np.stack(
        [cv.blur(im.min(2).astype("f"), (3, 3)) for im in patches]
    )


def scores(patches, predict):
    values = [fields(patches[i : i + 16], predict) for i in range(0, len(patches), 16)]
    return [np.concatenate(a) for a in zip(*values, strict=True)]


class Patch:
    def __init__(self, train, calibration, seed):
        self.predict = model(desc(train), seed)
        usual, _ = scores(train, self.predict)
        self.offset = usual.max(0) * 0.5
        raw, light = scores(calibration, self.predict)
        self.limits = {
            "direct": raw.max(),
            "adjusted": (raw - self.offset).max(),
            "bright": light.max(),
        }

    def locate(self, shape, views):
        raw, light = fields([a for a, _ in views], self.predict)
        maps = {"direct": raw, "adjusted": raw - self.offset, "bright": light}
        results = {}
        for name, signal in maps.items():
            limit = self.limits[name]
            bound = limit * (0.85 if name == "bright" else 0.5)
            results[name] = render(shape, views, detect(signal - bound, limit - bound))
        results["union"] = results["direct"] | results["bright"]
        results["combined"] = results["adjusted"] | results["bright"]
        return results
