"""Learn additive visual measurements that stay stable as parts move."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def describe(image):
    small = cv.resize(image, (128, 128), interpolation=cv.INTER_AREA).astype("f")
    patch = small.reshape(32, 4, 32, 4, 3)
    gray = cv.cvtColor(small.astype("uint8"), cv.COLOR_BGR2GRAY).astype("f")

    def pool(x):
        return x.reshape(32, 4, 32, 4).mean((1, 3))

    # Keep gradient and blur inputs integer-valued to avoid alignment-dependent
    # last-bit changes in the descriptor across repeated CPU runs.
    gradient = abs(cv.Sobel(gray, cv.CV_32F, 1, 0)) + abs(
        cv.Sobel(gray, cv.CV_32F, 0, 1)
    )
    texture = np.stack(
        [
            pool(gradient),
            pool(abs(gray - cv.GaussianBlur(gray.astype("uint8"), (9, 9), 2))),
            np.sqrt(pool(gray**2).astype("d")).astype("f"),
            patch.max((1, 3, 4)) - patch.min((1, 3, 4)),
        ],
        -1,
    )
    return np.concatenate([patch.mean((1, 3)), patch.std((1, 3)), texture], -1)


def scramble(batch):
    """Independently permute images for every location, keeping each cell intact."""
    n, k, _ = batch.shape
    order = torch.rand(n, k).argsort(0)
    return batch[order, torch.arange(k)]


def objective(values):
    centered = values - values.mean(0)
    total = centered.sum(1)
    spatial = centered.flatten(0, 1)
    covariance = spatial.T @ spatial / len(spatial)
    power = covariance.diag().clamp_min(0.0001)
    ratio = total.square().mean(0) / (values.size(1) * power)
    # Discourage constant outputs and multiple copies of the same measurement.
    return (
        torch.log1p(ratio).mean()
        + 2 * (power.sqrt() - 1).square().mean()
        + (covariance - torch.diag_embed(power)).square().mean()
    )


@dataclass
class CellTotals:
    center: torch.Tensor
    scale: torch.Tensor
    net: nn.Module
    expected: torch.Tensor
    noise: torch.Tensor

    @classmethod
    def fit(cls, train, seed, *, shuffled=False, steps=400):
        x = torch.as_tensor(train, dtype=torch.float32).flatten(1, 2)
        center = x.mean((0, 1))
        scale = x.std((0, 1)).clamp_min(1)
        z = (x - center) / scale
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(x.size(-1), 24), nn.SiLU(), nn.Linear(24, 8))
            opt = torch.optim.AdamW(net.parameters(), lr=0.006)
            for _ in range(steps):
                batch = z[torch.randint(len(z), (16,))]
                mixed = scramble(batch)
                loss = objective(net(mixed if shuffled else batch))
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            values = net.eval()(z)
            expected = values.mean(0)
            noise = values.sum(1).std(0).clamp_min(0.001)
        return cls(center, scale, net, expected, noise)

    @torch.no_grad()
    def evaluate(self, images):
        x = torch.as_tensor(images, dtype=torch.float32)
        values = self.net((x.flatten(1, 2) - self.center) / self.scale)
        delta = values - self.expected
        error = delta.sum(1) / self.noise
        scores = error.square().mean(1).sqrt()
        direction = error / self.noise
        # The signed contributions sum to the squared standardized discrepancy.
        signed = (delta * direction[:, None]).sum(-1)
        return scores.numpy(), signed.reshape(x.shape[:3]).numpy(), delta


def activity(delta):
    """Typical magnitude of changes at each site, relative to other locations."""
    power = delta.square().mean(0)
    return (power / power.mean(0).clamp_min(1e-8)).mean(-1).sqrt()


def footprint(delta, shape):
    """Separate the normal workspace from static parts of the scene."""
    strength = activity(delta).reshape(32, 32).numpy()
    blurred = cv.GaussianBlur(strength, (5, 5), 1)
    image = cv.normalize(blurred, None, 0, 255, cv.NORM_MINMAX, dtype=cv.CV_8U)
    _, mask = cv.threshold(image, 0, 1, cv.THRESH_BINARY | cv.THRESH_OTSU)
    return cv.resize(mask.astype("f"), shape[::-1]) > 0.5


def interventions(train, seed):
    """Suppress a variable region or duplicate its contents in another region."""
    rng = np.random.default_rng(seed)
    template = np.median(train, axis=0)
    noise = train.std(0).clip(1)
    data = []
    for _ in range(3):
        removed = train.copy()
        added = train.copy()
        for i, image in enumerate(train):
            change = np.square((image - template) / noise).mean(-1)
            size = int(rng.integers(3, 10))
            windows = cv.boxFilter(change, -1, (size, size), anchor=(0, 0))[
                : 33 - size, : 33 - size
            ]
            y, x = np.unravel_index(windows.argmax(), windows.shape)
            a, b = rng.integers(33 - size, size=2)
            removed[i, y : y + size, x : x + size] = template[
                y : y + size, x : x + size
            ]
            added[i, a : a + size, b : b + size] = image[y : y + size, x : x + size]
        data.extend([removed, added])
    return np.concatenate([train, *data])


def totals(model, images):
    x = torch.from_numpy(images).flatten(1, 2)
    with torch.no_grad():
        values = model.net((x - model.center) / model.scale)
        return torch.asinh((values - model.expected).sum(1) / model.noise)


class ChangeType(nn.Sequential):
    @classmethod
    def fit(cls, values, seed, steps=300):
        if len(values) % 7:
            raise ValueError("Expected originals and three pairs of interventions")
        labels = torch.tensor([0, 1, 2, 1, 2, 1, 2]).repeat_interleave(len(values) // 7)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = cls(nn.Linear(values.shape[1], 24), nn.SiLU(), nn.Linear(24, 3))
            opt = torch.optim.AdamW(net.parameters(), lr=0.006)
            for _ in range(steps):
                idx = torch.randint(len(labels), (128,))
                loss = nn.functional.cross_entropy(
                    net(values[idx]), labels[idx], weight=torch.tensor([3.0, 1.0, 1.0])
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        return net.eval()

    @torch.no_grad()
    def classify(self, values):
        logits = self(values)
        return (torch.logsumexp(logits[:, 1:], 1) - logits[:, 0]).tolist(), (
            logits[:, 1] > logits[:, 2]
        ).tolist()
