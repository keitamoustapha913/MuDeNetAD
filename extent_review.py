"""Learn the extent of candidate damage from normal images with simulated changes."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def simulate(image, rng):
    h, w = image.shape[:2]
    center = (rng.integers(0, w), rng.integers(0, h))
    radii = tuple(np.exp(rng.uniform(np.log(4), np.log(40), 2)).astype(int))
    truth = cv.ellipse(
        np.zeros((h, w), "uint8"), center, radii, rng.uniform(0, 180), 0, 360, 1, -1
    )
    alpha = cv.GaussianBlur(truth.astype("f"), (0, 0), rng.uniform(0.3, 3))
    if rng.random() < 0.5:
        fill = np.roll(image, (h // 3, w // 3), axis=(0, 1))
    else:
        fill = rng.uniform(0, 255, 3).astype("f")
    mix = (alpha * rng.uniform(0.25, 1))[..., None]
    return np.uint8(image * (1 - mix) + fill * mix), truth.astype(bool)


def describe(image, field, mask):
    """Describe candidate pixels and a band around the predicted boundary."""
    x, y, w, h = cv.boundingRect(mask.astype("uint8"))
    if w == 0:
        raise ValueError("Empty proposal")
    pad = 12
    box = np.s_[max(0, y - pad) : y + h + pad, max(0, x - pad) : x + w + pad]
    m = mask[box].astype("uint8")
    color = image[box].astype("f") / 255
    gray = color.mean(-1)
    local = cv.resize(field, mask.shape[::-1])[box]
    signed = cv.distanceTransform(m, cv.DIST_L2, 5) - cv.distanceTransform(
        1 - m, cv.DIST_L2, 5
    )
    core = m.astype(bool)
    outer = (signed < 0) & (signed >= -6)
    if not outer.any():
        outer = core
    center = color[core].mean(0)
    background = color[outer].mean(0)
    direction = center - background
    values = [
        np.clip(signed, -15, 15) / 5,
        np.log1p(local) / 5,
        local / (1 + local[core].max()),
        np.linalg.norm(color - center, axis=2),
        np.linalg.norm(color - background, axis=2),
        ((color - background) @ direction / (0.002 + direction @ direction)).clip(
            -2, 3
        ),
    ]
    for k in (3, 7, 15):
        values.extend(
            [
                gray - cv.blur(gray, (k, k)),
                cv.blur(m.astype("f"), (k, k)),
                cv.blur(local, (k, k)) / (1 + local[core].max()),
            ]
        )
    return box, np.dstack(values).astype("f")


def examples(detector, images, seed, steps):
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        image, truth = simulate(images[rng.integers(len(images))], rng)
        field = detector.field(image)
        # Discard simulations whose dominant signal lies outside the intervention.
        ratio = field / detector.scale
        peak = np.unravel_index(ratio.argmax(), ratio.shape)
        if not cv.resize(
            truth.astype("uint8"), ratio.shape[::-1], interpolation=cv.INTER_NEAREST
        )[peak]:
            continue
        from local_outline import outline

        mask = outline(field, detector.scale, 0, truth.shape)
        box, features = describe(image, field, mask)
        yield features, truth[box], mask[box], int(truth.sum())


def fit(detector, images, seed=42, steps=400):
    rng = np.random.default_rng(seed)
    data = []
    for features, target, _, _ in examples(detector, images, seed, steps):
        idx = rng.integers(target.size, size=512)
        data.append(np.c_[features.reshape(target.size, -1)[idx], target.ravel()[idx]])
    if len(data) < 2:
        raise ValueError("Too few detected synthetic interventions")
    samples = torch.from_numpy(np.concatenate(data))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(samples.size(1) - 1, 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(600):
            batch = samples[torch.randint(len(samples), (512,))]
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(batch[:, :-1]).flatten(), batch[:, -1]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net, len(data)


@torch.no_grad()
def segment(net, features):
    raw = net(torch.from_numpy(features)).squeeze(-1).numpy()
    return raw > 0


def closer(base, proposal, estimate):
    """Choose the nonempty area closer to the neural estimate on a log scale."""
    if min(base, proposal, estimate) <= 0:
        return False
    return abs(np.log(proposal / estimate)) < abs(np.log(base / estimate))


def refine(net, image, field, proposal):
    box, features = describe(image, field, proposal)
    result = np.zeros_like(proposal)
    result[box] = segment(net, features)
    return result


def supported(base, proposal, estimate):
    """Reject extrapolation larger than the original disagreement in area."""
    return closer(base, proposal, estimate) and abs(
        int(estimate) - int(proposal)
    ) <= abs(int(proposal) - int(base))


class ExtentReview:
    """Refine a larger contextual proposal only with agreement on expected area."""

    def __init__(self, train, valid):
        from patch_context import ContextReview

        self.context = ContextReview(train, valid)
        self.nets = [fit(self.context.detector, train, seed)[0] for seed in (42, 7)]

    def review(self, image, base):
        proposal = self.context.review(image, base)
        if proposal.sum() <= base.sum():
            return base
        field = self.context.detector.field(image)
        outputs = [refine(net, image, field, proposal) for net in self.nets]
        if all(supported(base.sum(), proposal.sum(), mask.sum()) for mask in outputs):
            return outputs[0]
        return base
