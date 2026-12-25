"""Measure spurious expansion on intact masks before extending a local prediction."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .fragment_extent import LIMIT, FragmentContext, example, inputs, patch, score

LEVELS = (-1, 0, 1, 2, 3)


@torch.no_grad()
def probe(images, net, seed, n=1024):
    """Measure additions on exact masks, false alarms and noisy synthetic masks."""
    if n < 16 or n % 16:
        raise ValueError("Expected complete batches of 16")
    rng = np.random.default_rng(seed)
    counts = []
    for _ in range(n // 16):
        data = []
        truth = []
        for i in range(16):
            v, t = example(images, rng, fragments=False)
            if i % 4 == 0:
                v[:, :, -1] = 2 * t.astype("f") - 1
            elif i % 4 == 1:
                v = inputs(patch(images, rng, 64), v[:, :, -1] > 0)
                t = np.zeros_like(t)
            data.append(v)
            truth.append(t > 0)
        x = np.stack(data)
        batch = torch.from_numpy(x).permute(0, 3, 1, 2)
        z = (
            torch.stack(
                [
                    torch.rot90(net(torch.rot90(batch, k, [2, 3]))[:, 0], -k, [1, 2])
                    for k in range(4)
                ]
            )
            .mean(0)
            .numpy()
        )
        proposed = z[:, None] > np.float32(LEVELS)[:, None, None]
        added = proposed & (x[:, None, :, :, -1] <= 0)
        counts.append(
            np.stack(
                [(added & np.stack(truth)[:, None]).sum((2, 3)), added.sum((2, 3))], -1
            )
        )
    return np.concatenate(counts)


def calibrate(counts):
    hits, added = np.moveaxis(counts.astype(float), 2, 0)
    if np.any(hits > added) or np.any(hits < 0) or hits[::4].any() or hits[1::4].any():
        raise ValueError("Invalid synthetic additions")
    rng = np.random.default_rng(42)
    controls = {}
    for name, c in [("clean", added[1::4]), ("exact", added[::4])]:
        draws = rng.integers(len(c), size=(1000, len(c)))
        controls[name] = {
            "mean": c.mean(0).tolist(),
            "upper": np.quantile(c[draws].mean(1), 0.95, axis=0).tolist(),
        }
    return {
        **controls,
        "hits": hits.sum(0).astype(int).tolist(),
        "added": added.sum(0).astype(int).tolist(),
    }


def samples(val, model, seed):
    return {
        k: calibrate(probe(val, model, seed + offset))
        for k, offset in [("primary", 197), ("repeat", 198)]
    }


def threshold(reports, side, *, budget=0.5, upper=True, scale=True):
    """Choose the least restrictive tested logit satisfying both calibration checks."""
    key = "upper" if upper else "mean"
    factor = max(1, (side / 64) ** 2) if scale else 1
    allowed = np.ones(len(LEVELS), dtype=bool)
    if not reports:
        raise ValueError("Missing calibration")
    for report in reports.values():
        risk = np.maximum(report["clean"][key], report["exact"][key])
        precision = np.asarray(report["hits"]) / np.maximum(report["added"], 1)
        allowed &= (precision >= 0.8) & (risk * factor <= budget)
    for level, ok in zip(LEVELS, allowed, strict=True):
        if ok:
            return level
    return None


@dataclass
class CalibratedGrowth:
    prior: object
    model: object = None
    report: dict | None = None

    @classmethod
    def learn(cls, train, val, seed=42):
        from .join_extent import JoinDetector

        prior = JoinDetector.learn(train, val, seed)
        stage = prior
        while not isinstance(stage, FragmentContext):
            stage = stage.prior
        if stage.model is not None:
            return cls(prior)
        net = stage.edge_model
        report = {"primary": calibrate(probe(val, net, seed + 197))}
        if threshold(report, 40) is None:
            return cls(prior)
        return cls(prior, net, report)

    def predict(self, image):
        mask = self.prior.predict(image)
        if self.model is None or not mask.any():
            return mask
        _, _, w, h = cv.boundingRect(np.uint8(mask))
        if max(w, h) > LIMIT:
            return mask
        cutoff = threshold(self.report, max(40, 2 * max(w, h)))
        if cutoff is None:
            return mask
        return mask | (score(self.model, image, mask) > cutoff)
