"""Learn whether a registered footprint looks empty or merely cropped."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .landmark_targets import correspondence
from .set_completion import hide_one
from .vacancy import descriptors


def shrink(field):
    return cv.resize(np.float32(field), (16, 16), interpolation=cv.INTER_AREA)


def window(vacancy, field, center, shape):
    xy = vacancy.coords + center
    grid = np.float32(xy * vacancy.scale - 0.5)
    valid = ((xy >= 0) & (xy < shape[::-1])).all(-1)
    response = cv.remap(
        field, grid, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    )
    return np.rint(255 * np.stack([shrink(response * valid), shrink(valid)])).astype(
        np.uint8
    )


def examples(vacancy, train, rows):
    ordered = correspondence(rows[:, :-1, :2])
    guesses = vacancy.completion.predict(hide_one(ordered)[0]).reshape(ordered.shape)
    result = []
    for image, centers in zip(train, guesses, strict=True):
        field = vacancy.score(descriptors(image))
        result.extend(
            window(vacancy, field, point, image.shape[:2]) for point in centers
        )
    return np.stack(result)


def crop(values, margin):
    grid = torch.arange(values.shape[-1])
    half = len(grid) // 2
    keep = (grid >= (margin - half).clamp(min=0)) & (
        grid < len(grid) + (margin + half).clamp(max=0)
    )
    return values * (keep[:, 0, None, :] & keep[:, 1, :, None])[:, None]


@dataclass
class CropEvidence:
    mask: torch.Tensor
    net: nn.Module
    visibility: bool
    limit: float | None = None

    def features(self, values):
        flat = values[:, 0, self.mask]
        cover = values[:, 1, self.mask].mean(1, keepdim=True)
        if not self.visibility:
            cover = torch.ones_like(cover)
        idx = torch.linspace(0, flat.shape[1] - 1, 17).round().long()
        return torch.cat([flat.sort(1).values[:, idx], cover], 1)

    @classmethod
    def fit(cls, samples, masks, seed, *, visibility=True, steps=400):
        grid = np.stack([np.rint(shrink(m) * 255) for m in masks])
        mask = torch.tensor(grid.mean(0) > 127)
        if not mask.any() or not len(samples):
            return None
        x = torch.tensor(samples, dtype=torch.float32) / 255
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(18, 16), nn.SiLU(), nn.Linear(16, 1))
            model = cls(mask, net, visibility)
            opt = torch.optim.AdamW(net.parameters(), lr=0.004)
            for _ in range(steps):
                values = x[torch.randint(len(x), (128,))]
                margin = torch.randint(-16, 17, (128, 2, 1))
                normal = torch.randint(2, (128,)).bool()
                # Cropped normal observations should not act as proof of absence.
                values[normal] = crop(values[normal], margin[normal])
                values[:, 0] *= torch.where(normal, 1.0, torch.rand(len(normal)))[
                    :, None, None
                ]
                logits = net(model.features(values)).flatten()
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, normal.float()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
        return model

    @torch.no_grad()
    def score(self, samples):
        values = torch.tensor(samples, dtype=torch.float32) / 255
        return self.net(self.features(values)).flatten().numpy()

    def calibrate(self, samples):
        if not len(samples):
            raise ValueError("Expected normal validation samples")
        # Match the single-image inference path at the strict minimum.
        self.limit = min(float(self.score(x[None])[0]) for x in samples)

    def missing(self, sample):
        if self.limit is None:
            raise ValueError("Calibrate with normal validation images before inference")
        return bool(self.score(sample[None])[0] < self.limit)


def registered_sample(model, image, center):
    vacancy = model.vacancy
    return window(vacancy, vacancy.score(descriptors(image)), center, image.shape[:2])


@dataclass
class CropVacancy:
    """Apply learned appearance evidence only after the role predictor abstains."""

    model: object
    evidence: CropEvidence

    @classmethod
    def calibrate(cls, model, evidence, validation, held):
        samples = []
        for image, row in zip(validation, held, strict=True):
            center = model.proposals(image, row)["registered"][0]
            samples.append(registered_sample(model, image, center))
        evidence.calibrate(np.stack(samples))
        return cls(model, evidence)

    def predict(self, image, row):
        if not self.model.candidate(row):
            return None
        proposals = self.model.proposals(image, row)
        name = self.model.selected
        center, mask, score = proposals[name]
        if score >= self.model.limits[name]:
            center, mask, _ = proposals["registered"]
            if not self.evidence.missing(registered_sample(self.model, image, center)):
                return None
        return self.model.vacancy.project(image.shape[:2], center, mask)
