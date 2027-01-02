"""Measure the separate contributions of color rarity, position and hidden-center prediction."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_dense_identity import context, fit, grid
from .shared_dense_transfer import metrics


def priors(train, centers):
    x = torch.from_numpy(train.reshape(-1, 3))
    ids = torch.cat([torch.cdist(v, centers).argmin(1) for v in x.split(8192)]).reshape(
        train.shape[:-1]
    )
    counts = torch.zeros((*train.shape[1:3], len(centers)))
    counts.scatter_add_(
        2,
        ids.permute(1, 2, 0),
        torch.ones_like(ids, dtype=torch.float).permute(1, 2, 0),
    )
    total = counts.sum((0, 1))
    base = (total + 1) / (total.sum() + len(total))
    return base, (counts + base) / (len(train) + 1)


def distributions(base, local, pred):
    combined = (pred * local).sqrt()
    return {
        "global": base,
        "position": local,
        "context": pred,
        "both": combined / combined.sum(-1, keepdim=True).clamp_min(1e-12),
    }


@torch.no_grad()
def fields(state, train, images, nvalid):
    model, centers = state
    base, local = priors(train, centers)
    scores = {}
    errors = {}
    for start in range(0, len(images), 12):
        batch = images[start : start + 12]
        probs = model(
            torch.from_numpy(np.stack([context(im) for im in batch]))
        ).softmax(-1)
        gap = (
            (torch.from_numpy(np.stack(batch))[..., None, :] - centers).square().sum(-1)
        )
        n = min(len(batch), max(nvalid - start, 0))
        for name, p in distributions(base, local, probs).items():
            if n:
                error = torch.broadcast_to(p, probs.shape)[
                    :n
                ] @ centers - torch.from_numpy(np.stack(batch[:n]))
                errors[name] = errors.get(name, 0.0) + float(error.square().mean()) * n
            value = -(p.clamp_min(1e-12).log() - gap / (2 * 0.08**2)).logsumexp(-1)
            scores.setdefault(name, []).extend(
                cv.blur(v, (3, 3)) for v in value.clamp_min(0).sqrt().numpy()
            )
    return scores, {k: 127.5 * np.sqrt(v / nvalid) for k, v in errors.items()}


def evaluate(root, predictor=None, extra=0):
    train = np.stack(
        [grid(read(p)) for p in sorted(root.glob("train/good/*.png"))[:96]]
    )
    valid = [grid(read(p)) for p in sorted(root.glob("validation/good/*.png"))]
    if extra:
        paths = sorted(root.glob("train/good/*.png"))[96 : 96 + extra]
        valid.extend(grid(read(p)) for p in paths)
    images = valid.copy()
    labels = []
    truth = []
    for path in sorted(root.glob("test/*/*.png")):
        label = path.parent.name
        im = read(path)
        images.append(grid(im))
        labels.append(label)
        truth.append(
            np.zeros(im.shape[:2], bool)
            if label == "good"
            else load_mask(root, label, path, im.shape[:2])
        )
    for seed in (42, 7):
        if predictor is None:
            scores, errors = fields(fit(train, seed), train, images, len(valid))
        else:
            scores, errors = predictor(train, images, len(valid), seed)
        for name, values in scores.items():
            if errors is not None:
                yield f"{root.name} {seed} {name} validation_rmse {errors[name]:.3f}"
            half = max(float(v.max()) for v in values[: len(valid)]) / 2
            for kind in ("logical", "structural", "combined"):
                idx = [
                    i
                    for i, label in enumerate(labels)
                    if label == "good"
                    or kind == "combined"
                    or label == kind + "_anomalies"
                ]
                maps = [values[len(valid) + i] - half for i in idx]
                yield f"{root.name} {seed} {name} {kind} {metrics(maps, [truth[i] for i in idx], half)}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        for line in evaluate(root):
            print(line, flush=True)
