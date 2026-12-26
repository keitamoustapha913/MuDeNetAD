"""Learn local part appearance from projected inventories, then search free space."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .withheld_object import regions


def appearance(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    planes = [gray]
    for width in (3, 9, 19):
        mean = cv.blur(gray, (width, width))
        contrast = np.sqrt(np.maximum(0, cv.blur(gray**2, (width, width)) - mean**2))
        planes.extend([mean, contrast, abs(gray - mean)])
    return np.dstack(planes)


def train_material(inventory, train, area, seed):
    rng = np.random.default_rng(seed)
    samples = []
    for im in train:
        mask = regions(inventory, im) > 0
        parts = cv.erode(mask.astype("uint8"), np.ones((5, 5), np.uint8)) > 0
        free = area & (
            cv.dilate(mask.astype("uint8"), np.ones((11, 11), np.uint8)) == 0
        )
        if not parts.any() or not free.any():
            continue
        x = appearance(im).reshape(-1, 10)
        samples.append([x[rng.choice(np.flatnonzero(m), 384)] for m in (free, parts)])
    x = torch.from_numpy(np.stack(samples)).transpose(0, 1).reshape(2, -1, 10)
    mean = x.mean((0, 1))
    std = x.std((0, 1)).clamp_min(0.01)
    x = (x - mean) / std
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Linear(10, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.005)
        for _ in range(1200):
            scores = model(x[:, torch.randint(x.shape[1], (512,))])
            loss = (
                nn.functional.softplus(scores[0]).mean()
                + nn.functional.softplus(-scores[1]).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval(), mean, std


def strongest(field, area, width):
    positive = (field > 0) & area
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (width, width))
    joined = cv.morphologyEx(np.uint8(positive), cv.MORPH_CLOSE, kernel)
    _, labels = cv.connectedComponents(np.uint8((joined > 0) & area))
    weights = np.where(positive, field, 0)
    mass = np.bincount(labels.ravel(), weights=weights.ravel())
    mass[0] = 0
    i = mass.argmax()
    return float(mass[i]), (labels == i) & (i != 0)


class Substance:
    @classmethod
    def learn(cls, inventory, train, val, area, seed):
        model = cls()
        model.inventory = inventory
        model.area = area
        model.net, model.mean, model.std = train_material(inventory, train, area, seed)
        model.limits = {}
        for im in val:
            for name, (mass, _) in model.responses(im).items():
                model.limits[name] = max(mass, model.limits.get(name, 0))
        return model

    @torch.no_grad()
    def responses(self, im):
        x = torch.from_numpy(appearance(im))
        field = self.net((x - self.mean) / self.std).squeeze(-1).numpy()
        covered = np.uint8(regions(self.inventory, im) > 0)
        out = {}
        for margin in (1, 9):
            area = self.area & (
                cv.dilate(covered, np.ones((margin, margin), np.uint8)) == 0
            )
            for width in (5, 15, 25):
                out[f"{margin}_{width}"] = strongest(field, area, width)
        return out
