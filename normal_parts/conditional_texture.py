"""Estimate local texture and its uncertainty given position and surrounding color."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def observations(image):
    color = image.astype("f")
    gray = cv.cvtColor(color, cv.COLOR_BGR2GRAY)
    y, x = np.indices(gray.shape, dtype="f")[:, ::2, ::2]
    context = [x / gray.shape[1], y / gray.shape[0]]
    for size in (3, 13, 39):
        context.append(cv.blur(color, (size, size))[::2, ::2] / 255)
    detail = []
    for size in (3, 7, 15):
        deviation = abs(gray - cv.blur(gray, (size, size)))
        detail.append(np.log(0.3 + cv.blur(deviation, (5, 5))[::2, ::2]))
    return np.dstack(context), np.stack(detail, -1)


class ConditionalTexture(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(11, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 6)
        )

    @classmethod
    def learn(cls, normal, seed, steps=2500):
        rng = np.random.default_rng(seed)
        rows = []
        for image in normal[::3]:
            context, detail = observations(image)
            data = np.dstack([context, detail]).reshape(-1, 14)
            rows.append(data[rng.integers(len(data), size=4096)])
        samples = torch.from_numpy(np.concatenate(rows))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = cls()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
            for _ in range(steps):
                batch = samples[torch.randint(len(samples), (1024,))]
                mean, log_std = model.network(batch[:, :11]).chunk(2, -1)
                residual = (batch[:, 11:] - mean) * (-log_std).exp()
                loss = (log_std + 0.5 * residual.square()).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        model.eval()
        model.fit_background(normal[::5])
        return model

    @torch.no_grad()
    def excess(self, image):
        context, detail = observations(image)
        mean, log_std = self.network(torch.from_numpy(context)).chunk(2, -1)
        scale = np.maximum(np.exp(log_std.numpy()), 0.15)
        return ((detail - mean.numpy()) / scale).mean(-1)

    def fit_background(self, normal):
        peak = None
        for image in normal:
            field = self.excess(image)
            peak = field if peak is None else np.maximum(peak, field)
        self.background = cv.dilate(peak, np.ones((7, 7), np.uint8)).clip(0)

    def fields(self, image):
        field = self.excess(image)
        score = cv.blur(field - 0.8 * self.background, (5, 5))
        # The widest context window extends 19 pixels either side.
        score[:10] = score[-10:] = score[:, :10] = score[:, -10:] = -np.inf
        return score, cv.blur(field, (5, 5))

    def calibrate(self, validation):
        self.limit = max(0.0, max(self.fields(im)[0].max() for im in validation))

    def predict(self, image):
        score, raw = self.fields(image)
        peaks = score > self.limit
        # Expand only near confident peaks. The background envelope can
        # suppress a crack's edges where they touch an ordinary contour.
        nearby = cv.dilate(np.uint8(peaks), np.ones((11, 11), np.uint8))
        _, labels = cv.connectedComponents(np.uint8((raw > self.limit) & (nearby > 0)))
        mask = np.isin(labels, np.unique(labels[peaks]))
        return np.float32(
            mask.repeat(2, 0).repeat(2, 1)[: image.shape[0], : image.shape[1]]
        )
