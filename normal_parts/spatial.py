"""Learn patch normality and spatial compatibility from normal photographs."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def patches(image):
    """Describe local color, texture, and changes of texture at several scales."""
    im = image.astype("f") / 255
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    color = np.stack([gray, im[:, :, 2] - im[:, :, 1], im[:, :, 1] - im[:, :, 0]], 2)
    bands = [abs(gray - cv.blur(gray, (k, k))) for k in (3, 7, 17)]
    raw = np.dstack([color, *bands])
    parts = []
    for k in (3, 11, 31):
        mean = cv.blur(raw, (k, k))
        spread = np.sqrt(np.maximum(0, cv.blur(raw**2, (k, k)) - mean**2))
        parts.extend([mean[::3, ::3], spread[::3, ::3]])
    return np.concatenate(parts, axis=2)


class SpatialNet(nn.Module):
    """Distinguish true patches from displaced and synthetically altered patches."""

    def __init__(self, dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(dim, 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(48 + 10, 48), nn.SiLU(), nn.Linear(48, 3)
        )
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("scale", torch.ones(dim))

    def forward(self, x, coordinates):
        encoded = self.encoder((x - self.mean) / self.scale)
        return self.classifier(torch.cat((encoded, coordinates), -1))

    @classmethod
    def learn(cls, normal, seed):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        samples = []
        step = max(1, len(normal) // 96)
        for im in normal[::step]:
            f = patches(im)
            idx = rng.integers(f.shape[0] * f.shape[1], size=4096)
            samples.append((f.reshape(-1, f.shape[-1])[idx], idx))
        model = cls(f.shape[-1])
        model.shape = im.shape[:2]
        model.grid = f.shape[:2]
        y, x = torch.meshgrid(
            *(torch.linspace(-1, 1, d) for d in model.grid), indexing="ij"
        )
        pos = torch.stack((x, y), -1).reshape(-1, 2)
        model.register_buffer(
            "coordinates",
            torch.cat(
                [pos, *[g(pos * k) for k in [3, 6] for g in [torch.sin, torch.cos]]], 1
            ),
        )
        data = torch.from_numpy(np.concatenate([s[0] for s in samples]))
        places = model.coordinates[np.concatenate([s[1] for s in samples])]
        model.mean.copy_(data.mean(0))
        model.scale.copy_(data.std(0).clamp_min(0.005))
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        n = 1024
        labels = torch.arange(3).repeat_interleave(n)
        for _ in range(1600):
            ids = torch.randint(len(data), (n,))
            real = data[ids]
            position = places[ids]
            fake = real.clone().reshape(n, 3, 12)
            # Vary color and high-frequency detail without moving the patch.
            shift = torch.randn(n, 1, 3) * 0.10
            fake[:, :, :3] += shift
            fake[:, :, 3:] *= torch.exp(torch.randn(n, 1, 1) * 0.65)
            inputs = torch.cat((real, real, fake.flatten(1)))
            coords = torch.cat((position, position.roll(1, 0), position))
            loss = nn.functional.cross_entropy(model(inputs, coords), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()

    @torch.no_grad()
    def raw(self, im):
        f = torch.from_numpy(patches(im)).flatten(0, 1)
        logits = self(f, self.coordinates).numpy().reshape(*self.grid, 3)
        return logits[:, :, 1:] - logits[:, :, :1]

    def calibrate(self, validation):
        values = np.stack([self.raw(im) for im in validation])
        # Estimating the variance and its extreme residual on the same
        # images biases the decision threshold towards frequent alarms.
        self.origin = np.median(values[::2], axis=0)
        self.spread = np.maximum(values[::2].std(0), 2.0)
        peaks = np.stack([self.energy(v) for v in values[1::2]])
        self.limit = np.quantile(peaks.max((1, 2)), 0.95)

    def energy(self, values):
        loss = (values - self.origin) / self.spread
        return cv.blur(np.maximum(loss, 0), (3, 3)).max(2)

    def predict(self, im):
        energy = self.energy(self.raw(im))
        # Recover connected support around a high-confidence anomaly.
        _, labels = cv.connectedComponents(np.uint8(energy > self.limit * 0.35))
        keep = np.unique(labels[energy > self.limit])
        if not len(keep):
            return np.zeros(self.shape, "f")
        mask = np.isin(labels, keep)
        return cv.resize(np.float32(mask), self.shape[::-1])

    @torch.no_grad()
    def appearance_field(self, normal, shape):
        """Pool the learned appearance embedding before injecting coordinates."""
        vectors = []
        for im in normal[:: max(1, len(normal) // 24)]:
            x = torch.from_numpy(patches(im)[::2, ::2])
            vectors.append(self.encoder((x - self.mean) / self.scale).numpy())
        field = np.mean(vectors, axis=0)
        field /= field.std((0, 1)) + 0.025
        return cv.resize(field, shape[::-1])


def axis_split(mask, field):
    """Split only where a boundary explains substantial appearance variation."""
    y, x = np.where(mask)
    values = field[mask].astype("d")
    values -= values.mean(0)
    total = np.square(values).sum()
    if total < 1e-8:
        return [mask]
    best = 0.25
    parts = [mask]
    for coord in (y, x):
        count = np.bincount(coord).cumsum()
        sums = np.stack([np.bincount(coord, weights=v).cumsum() for v in values.T], 1)
        # Between-group sum of squares divided by total sum of squares.
        gain = (
            np.square(sums).sum(1) * len(x) / (count * (len(x) - count)).clip(1) / total
        )
        gain[np.minimum(count, len(x) - count) < 0.1 * len(x)] = 0
        at = gain.argmax()
        if gain[at] > best:
            best = gain[at]
            first = np.zeros_like(mask)
            first[y, x] = coord <= at
            parts = [first, mask & ~first]
    return parts


@torch.enable_grad()
def separate(mask, field):
    """Fit a soft spatial assignment that explains the normal appearance field."""
    y, x = np.where(mask)
    if len(x) < 2:
        return [mask]
    raw = field[mask].astype("f")
    values = torch.from_numpy(raw - raw.mean(0))
    total = values.square().sum()
    if total < 1e-8:
        return [mask]

    # Normalize both axes together. A quadratic coordinate embedding allows
    # tilted, curved and enclosed regions without supplying a boundary.
    u, v = np.float32([x - x.mean(), y - y.mean()]) / max(np.ptp(x), np.ptp(y)) * 2
    basis = np.stack([u, v, np.ones_like(u), u**2, v**2, u * v], 1)
    points = torch.from_numpy(basis).float()
    # Initialize the gate along the strongest appearance/position association.
    _, _, directions = torch.linalg.svd((points.T @ values).T, full_matrices=False)
    initial = directions[0].clone()
    initial[2] = 0
    weights = nn.Parameter(initial)
    opt = torch.optim.Adam([weights], lr=0.04)
    for step in range(160):
        # Anneal logits to turn two soft assignments into a discrete partition.
        probability = torch.sigmoid((points @ weights) * (3 + step * 0.25))
        mass = probability.mean()
        # Fraction of variance explained by two weighted means. Cap the
        # normalization below a 10% share so tiny outliers cannot dominate.
        projection = probability @ values
        gain = projection.square().sum() / (
            (mass * (1 - mass)).clamp_min(0.09) * len(x) * total
        )
        loss = (
            -gain + 0.002 * weights.square().sum() + 0.01 * weights[3:].square().sum()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    active = (points @ weights.detach() > 0).numpy()
    if min(active.mean(), 1 - active.mean()) < 0.1 or gain.detach() < 0.25:
        return [mask]
    # The sign of a singular vector is arbitrary. Give equivalent masks
    # the same order so it does not change the subsequent pseudo-labels.
    if (y[active].mean(), x[active].mean()) > (y[~active].mean(), x[~active].mean()):
        active = ~active
    first = np.zeros_like(mask)
    first[y, x] = active
    return [first, mask & ~first]


class LocalRange:
    """Learn which hidden feature values occur at each fixed patch location."""

    def __init__(self, encoder, normal):
        self.encoder = encoder
        self.shape = normal[0].shape[:2]
        first = self.features(normal[0])
        self.low = first.copy()
        self.high = first.copy()
        mean = first.copy()
        variance = np.zeros_like(first)
        for count, image in enumerate(normal[1:], 2):
            values = self.features(image)
            np.minimum(self.low, values, out=self.low)
            np.maximum(self.high, values, out=self.high)
            delta = values - mean
            mean += delta / count
            variance += delta * (values - mean)
        spread = np.sqrt(variance / len(normal))
        # Flat patches still have camera noise. Borrow a fraction of each
        # channel's typical deviation to keep quiet locations well behaved.
        self.scale = spread + 0.15 * spread.mean((0, 1)).clip(0.01)

    @torch.no_grad()
    def features(self, image):
        model = self.encoder
        raw = torch.from_numpy(patches(image))
        return model.encoder((raw - model.mean) / model.scale).numpy()

    def energy(self, image):
        values = self.features(image)
        excess = np.maximum(0, np.maximum(self.low - values, values - self.high))
        return cv.blur(np.linalg.norm(excess / self.scale, axis=-1), (7, 7))

    def calibrate(self, validation):
        self.limit = np.quantile([self.energy(im).max() for im in validation], 0.95)

    def predict(self, image):
        energy = self.energy(image)
        _, labels = cv.connectedComponents(np.uint8(energy > self.limit * 0.45))
        mask = np.isin(labels, np.unique(labels[energy > self.limit]))
        return cv.resize(
            np.float32(mask), self.shape[::-1], interpolation=cv.INTER_NEAREST
        )
