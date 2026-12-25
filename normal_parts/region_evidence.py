"""Learn whether a connected PixelNet response is consistent with a color edit."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .data import pose, translate
from .detector import box_mask
from .residual import synthesize


def eligible(model):
    """Leave independently moving patches to their local appearance model."""
    valid = model.template > 0.25
    for atlas in model.atlases:
        valid &= ~box_mask(
            valid.shape, atlas.anchor, atlas.extent + atlas.displacement + 8
        )
    return valid


def describe(scores, delta, spread, density):
    # A consistent color change can be visible even when the magnitude of
    # the residual falls within the range of normal illumination changes.
    intensity = delta.mean(1)
    chroma = delta - delta.mean(1, keepdims=True)
    norm = np.linalg.norm(chroma, axis=1)
    direction = np.linalg.norm(chroma.mean(0))
    return np.array(
        [
            np.log1p(len(scores)) / 6,
            density,
            scores.mean(),
            (scores > 0.9).mean(),
            (scores > 0.99).mean(),
            direction / (norm.mean() + 1),
            direction / 24,
            norm.mean() / 24,
            abs(intensity.mean()) / 48,
            abs(intensity).mean() / 48,
            spread.mean() / 24,
            (norm / (spread + 5)).mean(),
            np.linalg.norm(delta.mean(0)) / (np.linalg.norm(delta, axis=1).mean() + 1),
        ],
        dtype="f",
    )


def parts(base, valid, delta, scale):
    _, labels, stats, _ = cv.connectedComponentsWithStats(
        np.uint8(valid & (base > 0.625))
    )
    for index in np.flatnonzero(stats[1:, 4] >= 16) + 1:
        x, y, w, h, area = stats[index]
        window = np.s_[y : y + h, x : x + w]
        mask = labels[window] == index
        values = describe(
            base[window][mask],
            delta[window][mask],
            scale[window][mask].mean(1),
            area / (w * h),
        )
        yield window, mask, values


def extract(model, image, mode, valid):
    center = model.avg[mode]
    scale = model.scale[mode]
    base = model.pixel.score(image, center, scale)
    return list(parts(base, valid, image - center, scale))


def observations(model, images, valid):
    for image in images:
        shift = pose(image, model.template)
        aligned = translate(image, shift)
        yield shift, extract(model, aligned, model.global_code(aligned).argmax(), valid)


def examples(model, train, valid, seed):
    rng = np.random.default_rng(seed)
    ys, xs = np.where(valid)
    positive, negative = [], []
    side = min(160, *valid.shape)
    for image in train:
        aligned = translate(image, pose(image, model.template))
        mode = model.global_code(aligned).argmax()
        negative.extend(f for _, _, f in extract(model, aligned, mode, valid))
        for _ in range(3):
            j = rng.integers(len(xs))
            y = int(np.clip(ys[j] - side // 2, 0, valid.shape[0] - side))
            x = int(np.clip(xs[j] - side // 2, 0, valid.shape[1] - side))
            crop = np.s_[y : y + side, x : x + side]
            original = aligned[crop]
            edited, mask = synthesize(original, rng)
            alpha = rng.uniform(0.15, 1.0)
            altered = np.uint8(original * (1 - alpha) + edited * alpha)
            center, scale = model.avg[mode][crop], model.scale[mode][crop]
            base = model.pixel.score(altered, center, scale)
            for window, region, f in parts(base, valid[crop], altered - center, scale):
                overlap = mask[window][region].mean()
                if overlap > 0.75:
                    positive.append(f)
                elif overlap < 0.05:
                    negative.append(f)
    return negative, positive


def fit(seed, negative, positive):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(negative.shape[1], 24),
        nn.SiLU(),
        nn.Linear(24, 12),
        nn.SiLU(),
        nn.Linear(12, 1),
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
    classes = [torch.from_numpy(group) for group in (negative, positive)]
    target = (torch.arange(128) >= 64).float()
    for _ in range(500):
        batch = torch.cat(
            [group[torch.randint(len(group), (64,))] for group in classes]
        )
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(batch).flatten(), target
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval()


@torch.no_grad()
def scores(net, rows):
    return net(torch.from_numpy(np.stack(rows))).flatten().numpy()


@dataclass
class RegionEvidence:
    net: nn.Module
    valid: np.ndarray
    limit: float

    @classmethod
    def learn(cls, model, train, validation, seed):
        valid = eligible(model)
        if not valid.any():
            return None
        clean = [
            f
            for _, items in observations(model, validation, valid)
            for _, _, f in items
        ]
        negative, positive = examples(model, train, valid, seed)
        if not clean or not negative or not positive:
            return None
        with torch.random.fork_rng(devices=[]):
            net = fit(seed, np.stack(negative), np.stack(positive))
        # Require a typical synthetic response as well as a score outside
        # the range seen on clean views and unaffected training proposals.
        limit = max(
            0.0,
            float(scores(net, clean).max()),
            float(scores(net, negative).max()),
            float(np.median(scores(net, positive))),
        )
        return cls(net, valid, limit)

    def predict(self, model, image):
        shift, items = next(observations(model, [image], self.valid))
        if not items:
            return None
        mask = np.zeros_like(self.valid)
        values = scores(self.net, [f for _, _, f in items])
        for score, (window, region, _) in zip(values, items, strict=True):
            if score > self.limit:
                mask[window] |= region
        if not mask.any():
            return None
        return translate(np.uint8(mask), -np.array(shift)) > 0
