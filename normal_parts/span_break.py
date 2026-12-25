"""Learn local continuity by removing spans of normal material and offsetting cut ends."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .code_pixels import bins
from .context_absence import complete
from .material_span import Span, describe


def traces(mask):
    width = mask.sum(0)
    valid = np.flatnonzero(width)
    if not valid.size:
        return np.zeros((2, mask.shape[1]), np.float32)
    y, x = np.where(mask)
    centers = np.array(
        [
            np.median(part)
            for part in np.split(y[np.argsort(x)], np.cumsum(width[valid])[:-1])
        ]
    )
    return np.float32([width, np.interp(np.arange(len(width)), valid, centers)])


def inputs(batch):
    width, center = batch.unbind(1)
    move = (center[:, 1:] - center[:, :-1]).abs()
    return torch.stack(
        [
            width,
            torch.nn.functional.pad(move, (1, 0)),
            torch.nn.functional.pad(move, (0, 1)),
        ],
        1,
    )


def train_net(samples, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor(samples)
        size = x.shape[-1]
        net = nn.Sequential(
            nn.Conv1d(3, 12, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(12, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(12, 1, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(250):
            batch = x[torch.randint(len(x), (32,))].clone()
            start = torch.randint(2, size * 2 // 3, (32, 1))
            end = start + torch.randint(1, size // 3, (32, 1))
            col = torch.arange(size)[None]
            gap = (col >= start) & (col < end)
            jump = torch.rand(32, 1) < 0.5
            batch[:, 0][gap & ~jump] = 0
            batch[:, 1] += ((col >= start) & jump) * (
                torch.randn(32, 1).sign() * (0.5 + torch.rand(32, 1) * 1.5)
            )
            target = torch.where(jump, (col - start).abs() <= 1, gap)
            logits = net(inputs(batch))[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, target.float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@dataclass
class SpanBreak:
    span: object
    net: nn.Module
    section: slice
    width: float
    limit: float

    @classmethod
    def learn(cls, span, val, rows, seed):
        lo, hi = span.bounds
        margin = (hi - lo) // 10
        section = slice(lo + margin, hi - margin)
        data = np.stack([traces(mask[:, section]) for mask in span.samples])
        width = float(np.median(data[:, 0]))
        if width <= 0:
            return None
        net = train_net(data / width, seed)
        model = cls(span, net, section, width, 0.0)
        calibration = [
            model.sample(im, row)[1] for im, row in zip(val, rows["val"], strict=True)
        ]
        model.limit = max(float(model.scores(m).max()) for m in calibration)
        return model

    def sample(self, image, row):
        frame = Span.locate(self.span.centers, row[:-1, :2], self.span.half)
        return frame, frame.sample(self.span.colors[bins(image)])

    @torch.no_grad()
    def scores(self, mask):
        x = torch.tensor(traces(mask[:, self.section])[None] / self.width)
        return self.net(inputs(x))[0, 0].numpy()

    def predict(self, image, row, threshold):
        if not complete(row[:-1, 2], threshold):
            return None
        frame, mask = self.sample(image, row)
        _, w = describe(mask, self.span.bounds)
        if not self.span.width[0] <= w <= self.span.width[1]:
            return None
        scores = self.scores(mask)
        bad = scores > max(0, self.limit)
        if not bad.any() or bad.all():
            return None
        trace = traces(mask[:, self.section])
        good = ~bad & (trace[0] > 0)
        if not good.any():
            return None
        columns = np.arange(len(bad))
        line = np.interp(columns, columns[good], trace[1, good])
        region = np.zeros_like(mask)
        region[:, self.section] = bad[None] & (
            abs(np.arange(len(mask))[:, None] - line[None]) <= self.width / 2
        )
        return frame.project(image.shape[:2], region)
