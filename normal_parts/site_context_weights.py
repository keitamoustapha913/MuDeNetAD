"""Learn how much distant cells should influence a hidden cell's expected appearance."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn


def partners(z, side, count=8):
    """Rank possible source sites by multichannel correlation with the target."""
    n, m, d = z.shape
    coord = np.stack(np.indices((side, side)), axis=-1).reshape(m, 2)
    distance = np.max(abs(coord[:, None] - coord[None]), axis=-1)
    cross = (z.reshape(n, -1).T @ z.reshape(n, -1) / n).reshape(m, d, m, d)
    strength = np.square(cross).sum((1, 3))
    strength[distance < 3] = -np.inf
    if (np.isfinite(strength).sum(1) < count).any():
        raise ValueError("Too few distant sites")
    return np.argsort(-strength, axis=1)[:, :count]


@dataclass
class Relations:
    center: np.ndarray
    scale: np.ndarray
    sources: np.ndarray
    coefficients: np.ndarray
    evidence: torch.Tensor

    def predict(self, images):
        target = (images - self.center) / self.scale
        sources = target[:, self.sources]
        estimates = np.einsum("ntkd,tkdf->ntkf", sources, self.coefficients)
        estimates = np.concatenate(
            [np.zeros_like(target[:, :, None]), estimates], axis=2
        )
        return torch.from_numpy(target), torch.from_numpy(estimates)

    @classmethod
    def learn(cls, reference, probe, side=16):
        center = reference.mean(0)
        scale = reference.std(0).clip(3)
        z = (reference - center) / scale
        ids = partners(z, side)
        x = z[:, ids].transpose(1, 2, 0, 3)
        xt = x.swapaxes(-1, -2)
        cov = xt @ x / len(z)
        reg = np.eye(z.shape[2], dtype="f") * 0.05
        coeff = np.linalg.solve(cov + reg, xt @ z.transpose(1, 0, 2)[:, None] / len(z))
        result = cls(center, scale, ids, coeff, None)
        features = []
        for images in (reference, probe):
            truth, est = result.predict(images)
            error = est - truth[:, :, None]
            features.extend(
                [error.square().mean(0), abs(error).mean(0), est.square().mean(0)]
            )
        features.append(torch.zeros_like(features[0]))
        features[-1][:, 0] = 1
        result.evidence = torch.stack(features, -1)
        return result


def fit(groups, seed, steps=300):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(7, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for step in range(steps):
            evidence, y, x = groups[step % len(groups)]
            ids = torch.randint(len(evidence), (64,))
            weights = net(evidence[ids]).softmax(1).squeeze(-1)
            pred = (x[:, ids] * weights).sum(2)
            loss = (pred - y[:, ids]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def weights(model, net):
    return net(model.evidence).softmax(1).squeeze(-1)


def prepare(train):
    if len(train) <= 96:
        raise ValueError("Need reference photos before the two reserved groups")
    model = Relations.learn(train[:-96], train[-96:-48])
    return model, (model.evidence, *model.predict(train[-48:]))


def calibrated(errors, count):
    """Estimate each validation score's scale from the other validation photos."""
    if count < 2:
        raise ValueError("Need at least two validation images")
    healthy = errors[:count]
    total = healthy.sum(0, dtype=np.float64)
    others = (total - healthy) / (count - 1)
    ceiling = (healthy / others.clip(0.05)).max()
    return errors[count:] / (total / count).clip(0.05) > ceiling


WIDTHS = (1, 3, 5, 7, 9)


def masks(errors, count):
    result = [calibrated(errors, count)]
    amplitude = np.sqrt(errors).reshape(-1, 16, 16)
    for width in WIDTHS[1:]:
        pooled = np.stack([cv.blur(x, (width, width)).ravel() ** 2 for x in amplitude])
        result.append(calibrated(pooled, count))
    return [*result, np.sum(result, axis=0) >= 3]


def compare(model, validation, test, truth, networks):
    area, hit = truth
    actual, candidates = model.predict(np.concatenate([validation, test]))
    predictions = [
        candidates[:, :, 0],
        candidates[:, :, 1],
        candidates[:, :, 1:].mean(2),
    ]
    predictions.extend((candidates * weights(model, net)).sum(2) for net in networks)
    errors = []
    shifted = []
    peaks = []
    rows = []
    for predicted in predictions:
        cost = (actual - predicted).square().mean(2).numpy()
        errors.append(cost[: len(validation)].mean())
        n = len(validation)
        shifted.append((actual[:n] - predicted[:n].roll(1, 0)).square().mean().item())
        ratio = cost[n:] / cost[:n].mean(0).clip(0.05)
        peaks.append(int((hit[np.arange(len(test)), ratio.argmax(1)] > 0).sum()))
        mask = np.stack(masks(cost, n), axis=1)
        rows.append(
            np.stack(
                [
                    (mask * area[:, None]).sum(2),
                    np.broadcast_to(hit.sum(1)[:, None], mask.shape[:2]),
                    (mask * hit[:, None]).sum(2),
                ],
                -1,
            )
        )
    return np.array([errors, shifted, peaks]), np.stack(rows, 2)


def transfer(groups, target, seed):
    return fit([data for root, (_, data) in groups.items() if root != target], seed)
