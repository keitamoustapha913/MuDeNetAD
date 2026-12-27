"""Learn independent predictors from interior patches and surrounding appearance."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .data import pose, register, translate
from .discovery import appearance_modes


def fields(x, labels):
    groups = [x[labels == k] for k in np.unique(labels)]
    diff = np.std([g.mean(0, dtype="f") for g in groups], 0).mean(2)
    noise = np.mean([g.std(0, dtype="f").mean(2) for g in groups], 0)
    return diff, noise


def islands(diff):
    smooth = cv.GaussianBlur(diff, (0, 0), 2)
    bw = np.uint8(smooth > smooth.max() * 0.3)
    outer = np.zeros_like(bw)
    contours = cv.findContours(bw, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return None
    c = max(contours, key=cv.contourArea)
    cv.drawContours(outer, [c], 0, 1, -1)
    if outer.sum() < 0.05 * bw.size:
        return None
    holes = (outer > 0) & (bw == 0)
    _, _, stats, _ = cv.connectedComponentsWithStats(np.uint8(holes))
    candidates = []
    for x, y, w, h, area in stats[1:]:
        if area < outer.sum() * 0.02 or area < 0.5 * w * h:
            continue
        # Avoid the edges, where moving boundaries reveal the surrounding color.
        dx, dy = w // 6, h // 6
        inner = diff[y + dy : y + h - dy, x + dx : x + w - dx]
        candidates.append(
            (
                float(np.percentile(inner, 95)),
                (int(x + dx), int(y + dy), int(w - 2 * dx), int(h - 2 * dy)),
            )
        )
    if not candidates:
        return None
    return max(candidates)[1], outer > 0


def patch(im, box):
    x, y, w, h = box
    return cv.resize(im[y : y + h, x : x + w], (32, 32), interpolation=cv.INTER_AREA)


def classifier(crops, labels, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor(crops, dtype=torch.float32).permute(0, 3, 1, 2) / 127.5 - 1
        y = torch.tensor(labels, dtype=torch.long)
        net = nn.Sequential(
            nn.Conv2d(3, 12, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(12, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 24, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
            nn.Linear(24, len(np.unique(labels))),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(300):
            idx = torch.randint(len(x), (32,))
            pred = net(x[idx] + torch.randn(32, 3, 1, 1) * 0.025)
            loss = nn.functional.cross_entropy(pred, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


class Islands:
    @classmethod
    def learn(cls, train, val, seed, registration=register):
        labels = appearance_modes(train, seed)
        if len(np.unique(labels)) < 2:
            return None
        small = train[:, ::6, ::6]
        d, n = fields(small, labels)
        if (d > 2 * (n + 1)).mean() < 0.01:
            return None
        self = cls()
        aligned, self.template, _ = registration(train)
        d, n = fields(aligned, labels)
        proposal = islands(d)
        if proposal is None:
            return None
        self.box, self.outer = proposal
        self.core = (d > 2 * (n + 1)) & self.outer
        if not self.core.any():
            return None
        self.support = (d > 0.1 * d.max()) & self.outer
        x, y, w, h = self.box
        self.core[y : y + h, x : x + w] = False
        if not self.core.any():
            return None
        self.colors = np.stack([im[self.core].mean(0) for im in aligned])
        self.floor = float(self.colors.mean(1).min())
        self.centers = np.array(
            [self.colors[labels == k].mean(0) for k in np.unique(labels)]
        )
        crops = np.stack([patch(im, self.box) for im in aligned])
        self.net = classifier(crops, labels, seed)
        self.refs = np.stack([crops[labels == k].mean(0) for k in np.unique(labels)])
        rows = [self.measure(im)[0] for im in val]
        if not rows or any(a != b for a, b, *_ in rows):
            return None
        self.limit = np.max(np.array(rows)[:, 2:5], axis=0)
        return self

    @torch.no_grad()
    def measure(self, im):
        shift = pose(im, self.template)
        z = translate(im, shift)
        return self.aligned_measure(z), shift

    @torch.no_grad()
    def aligned_measure(self, z):
        color = z[self.core].mean(0)
        dist = np.linalg.norm(self.centers - color, axis=1)
        crop = patch(z, self.box)
        x = torch.tensor(crop, dtype=torch.float32).permute(2, 0, 1)[None] / 127.5 - 1
        p = self.net(x)[0].softmax(0).numpy()
        err = np.sqrt(((crop - self.refs) ** 2).mean((1, 2, 3)))
        return [
            int(dist.argmin()),
            int(p.argmax()),
            float(dist.min()),
            float(err.min()),
            float(1 - p.max()),
            float(color.mean()),
        ]

    def options(self, im):
        (a, b, drift, error, uncertain, brightness), shift = self.measure(im)
        masks = {}

        def add(key, mask):
            masks[key] = translate(np.uint8(mask), tuple(-v for v in shift)) > 0

        if a != b:
            add("conflict", self.support)
            if drift <= self.limit[0] * 2 and error <= self.limit[1]:
                add("pair", self.support)
            if error <= self.limit[1] and uncertain <= self.limit[2]:
                add("known", self.support)
        if drift > self.limit[0] * 2:
            add("drift", self.support)
        if brightness < self.floor * 0.5:
            add("empty", self.support)
        return masks


class IslandInspector:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, prior, train, val, seed):
        return cls(prior, Islands.learn(train, val, seed))

    def predict(self, im):
        if self.model is not None:
            options = self.model.options(im)
            for key in ("conflict", "drift"):
                if key in options:
                    return options[key]
        return self.prior.predict(im)
