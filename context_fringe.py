"""Learn which disputed pixels are consistent with synthetic missing material."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from context_gap import gray
from context_quorum import combine, predictions


def examples(image, masks, threshold):
    votes = combine(masks)
    if "core3" not in votes:
        return None
    core, outer = votes["core3"], votes["grow3"]
    disputed = outer & ~core
    strength = np.sum(masks, axis=0, dtype=np.float32) / 4
    light = gray(image).astype("f") / max(float(threshold), 1)
    distance = cv.distanceTransform((~core).astype("uint8"), cv.DIST_L2, 5)
    columns = [
        strength[disputed],
        np.log1p(distance[disputed]),
        np.log1p(light[disputed]),
    ]
    for field in [strength, (light > 1).astype("f")]:
        for w in (5, 17, 49, 97):
            columns.append(cv.blur(field, (w, w))[disputed])
    return core, disputed, np.column_stack(columns)


@torch.random.fork_rng(devices=[])
def train(rows, seed):
    torch.manual_seed(seed)
    x = torch.from_numpy(np.concatenate([r[0] for r in rows]))
    y = torch.from_numpy(np.concatenate([r[1] for r in rows])).float()
    if not len(y) or y.min() == y.max():
        raise ValueError("Insufficient disputed pixels")
    model = nn.Sequential(
        nn.Linear(x.size(1), 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    for _ in range(600):
        i = torch.randint(len(y), (512,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            model(x[i]).flatten(), y[i]
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.no_grad()
def refine(model, example):
    core, disputed, x = example
    out = core.copy()
    out[disputed] = model(torch.from_numpy(x)).flatten().numpy() > 0
    return out


def proposal(review, image):
    masks = [
        m
        for base, choice in review.members
        for m in predictions(base, image, {0: choice}).values()
    ]
    threshold = np.mean([base.threshold for base, _ in review.members])
    return examples(image, masks, threshold)


def exercises(images, threshold):
    from context_trial import practice

    rng = np.random.default_rng(116)
    for i, image in enumerate(images):
        pair = practice(image, threshold, rng, i % 3 != 0)
        if pair is not None:
            yield i, pair


def learn(review, images, seed=42):
    """Fit on new erasures of practice photos. Leave every fifth photo out."""
    from itertools import chain

    threshold = np.mean([base.threshold for base, _ in review.members])
    rows = []
    for i, (im, target) in exercises(chain(images[1::6], images[3::6]), threshold):
        if i % 5:
            e = proposal(review, im)
            if e is not None:
                rows.append((e[2], target[e[1]]))
    if not rows:
        return None
    labels = np.concatenate([y for _, y in rows])
    return train(rows, seed) if labels.any() and not labels.all() else None


def calibrate(review, images):
    """Measure disagreement on every fifth exercise, skipped during training."""
    from itertools import chain

    threshold = np.mean([base.threshold for base, _ in review.members])
    sizes = []
    for i, (im, _) in exercises(chain(images[1::6], images[3::6]), threshold):
        if i % 5 == 0:
            e = proposal(review, im)
            if e is not None:
                sizes.append(int(e[1].sum()))
    return max(sizes, default=0)


def bounded(model, example, limit):
    core, disputed, _ = example
    if disputed.sum() > limit:
        return core | disputed
    return refine(model, example)


def predict(review, model, image, prior, limit=None):
    if prior.any() or model is None:
        return prior
    example = proposal(review, image)
    if example is None:
        return prior
    return refine(model, example) if limit is None else bounded(model, example, limit)
