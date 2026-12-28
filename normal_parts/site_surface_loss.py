"""Find local material loss on aligned parts using synthetic occlusions."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import extent_dense


def sample(span, image):
    scores, lengths, grid = extent_dense.observe(image, span.dense)
    green = cv.remap(
        image[:, :, 1], grid[:2].reshape(-1, 106, 2).astype("f"), None, cv.INTER_LINEAR
    )
    return scores[:2], lengths[:2], green.reshape(2, 49, 106), grid[:2]


def batch(span, images):
    rows = [sample(span, im)[:3] for im in images]
    return tuple(map(np.stack, zip(*rows, strict=True)))


def fit(row, seed, steps=240):
    from torch import nn

    sc, lengths, x = row
    x = torch.tensor(x.reshape(-1, 49, 106)).float() / 128 - 1
    ok = (sc.ravel() > 0) & (lengths.ravel() >= 48)
    if not ok.any():
        return None
    x = x[ok]
    length = torch.tensor(lengths.ravel()[ok])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(1, 8, 5, padding=2),
            nn.SiLU(),
            nn.Conv2d(8, 12, 3, dilation=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(12, 12, 3, dilation=4, padding=4),
            nn.SiLU(),
            nn.Conv2d(12, 8, 3, dilation=6, padding=6),
            nn.SiLU(),
            nn.Conv2d(8, 1, 1),
        ).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        y, u = torch.meshgrid(torch.arange(49), torch.arange(106), indexing="ij")

        def rand():
            return torch.rand(12, 1, 1)

        # Mix in background along one side. Supervise only the visible loss.
        for _ in range(steps):
            idx = torch.randint(len(x), (12,))
            a = x[idx]
            cy = 24 + (rand() - 0.5).sign() * (6 + rand() * 5)
            cx = 20 + rand() * (length[idx, None, None] - 25)
            dx = (u - cx) / (5 + rand() * 14)
            dy = (y - cy) / (6 + rand() * 8)
            d = dx.square() + dy.square()
            m = ((1 - d) * 3).clamp(0, 1)
            bg = a[:, :5].mean(1, keepdim=True).clamp(max=-0.2)
            z = a + (bg - a) * m
            pred = net(torch.cat([z, a])[:, None])[:, 0]
            target = m * ((a - bg) > 0.25)
            loss = nn.functional.binary_cross_entropy_with_logits(
                pred,
                torch.cat([target, torch.zeros_like(target)]),
                pos_weight=torch.tensor(10.0),
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def measure(net, row, span, threshold):
    scores, lengths, green = row
    a = green.reshape(-1, 49, 106)
    x = torch.tensor(a).float() / 128 - 1
    raw = torch.cat([net(batch[:, None]) for batch in x.split(32)])[:, 0].numpy()
    smooth = np.stack([cv.blur(z, (7, 7)) for z in raw])[:, 15:34]
    width = np.stack(
        [(cv.blur(z.astype("f"), (5, 3))[6:43] > threshold).sum(0) for z in a]
    )
    expected, tolerance, _ = span.limits
    length = lengths.ravel()
    nearest = expected[abs(length[:, None] - expected).argmin(1)]
    col = np.arange(106)
    valid = (
        (col >= 18)
        & (col < np.minimum(length, nearest)[:, None] - 5)
        & (abs(length - nearest)[:, None] <= tolerance)
        & (scores.ravel()[:, None] > 0)
        & (length[:, None] >= 48)
    )
    scale = span.dense[3]
    eligible = (valid & (width <= scale / 2))[:, None] & (smooth > 0)
    field = np.where(eligible, smooth - width[:, None] / scale, -np.inf)
    return field.reshape(-1, 2, 19, 106), raw.reshape(-1, 2, 49, 106)


def project(grid, raw, point, shape, scale):
    _, labels = cv.connectedComponents(np.uint8(raw > 0))
    if not labels[point]:
        return np.zeros(shape, bool)
    component = labels == labels[point]
    origin = grid[0, 0]
    matrix = np.stack([grid[0, 1] - origin, grid[1, 0] - origin, origin], 1)
    core = cv.warpAffine(component.astype("f"), matrix, shape[::-1]) > 0.5
    size = 2 * round(scale / 2) + 1
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
    return cv.dilate(core.astype("B"), kernel) > 0


@dataclass
class SurfaceLoss:
    net: torch.nn.Module
    limit: float
    threshold: float

    @classmethod
    def learn(cls, span, train, validation, seed):
        if span is None or not len(train) or not len(validation):
            return None
        training = batch(span, train)
        threshold = brightness_split(training, span)
        if threshold is None:
            return None
        net = fit(training, seed)
        if net is None:
            return None
        field, _ = measure(net, batch(span, validation), span, threshold)
        # A nonnegative neural score and at most half a width imply a floor of -0.5.
        return cls(net, max(-0.5, float(field.max())), threshold)

    def predict(self, span, image, prior):
        if prior.any():
            return prior
        scores, lengths, green, grid = sample(span, image)
        field, raw = measure(self.net, (scores, lengths, green), span, self.threshold)
        if field.max() <= self.limit:
            return prior
        _, i, y, x = np.unravel_index(field.argmax(), field.shape)
        return project(grid[i], raw[0, i], (y + 15, x), prior.shape, span.dense[3])


def brightness_split(row, span):
    """Midpoint in log brightness between the learned silhouette and its surroundings."""
    _, lengths, green = row
    expected = span.limits[0]
    group = abs(lengths.ravel()[:, None] - expected).argmin(1)
    inside = np.stack(span.dense[-1])[group] > 0
    col = np.arange(inside.shape[-1])
    shaft = (col >= 18) & (col < expected[group, None] - 5)
    pixels = green.reshape(inside.shape)
    part = pixels[inside & shaft[:, None]]
    surroundings = pixels[~inside & shaft[:, None]]
    if not part.size or not surroundings.size:
        return None
    high, low = np.median(part), np.median(surroundings)
    if not high > low > 0:
        return None
    return float(np.sqrt(high * low))
