"""Learn whether the observed pair and connecting path belong together."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .endpoint_surface import patch
from .junction import observe


def describe(image, layout, turn, radius):
    im = np.ascontiguousarray(np.rot90(image, turn))
    ends = observe(im, layout, radius)
    if len(ends) != 2:
        return None
    joint = np.float32(
        [z for end in ends for z in (end.box[3], end.offset)] + ends[0].color.tolist()
    )
    views = np.stack(
        [
            cv.resize(patch(im, end.box, j), (16, 16), interpolation=cv.INTER_AREA)
            for j, end in enumerate(ends)
        ]
    ).astype("f")
    span = float(np.linalg.norm(ends[1].box[:2] - ends[0].box[:2]))
    area = min(e.box[2] * e.box[3] for e in ends)
    return joint, views, span, float(area)


def fit(x, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.shape[1], 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.006)
        for _ in range(600):
            a, b = x[torch.randint(len(x), (2, 128))]
            # Break one relationship at a time, keeping each observation realistic.
            altered = a.clone()
            for group, idx in enumerate(
                (slice(0, 2), slice(2, 4), slice(4, None), slice(1, 2), slice(3, 4))
            ):
                altered[group::5, idx] = b[group::5, idx]
            scores = net(torch.cat([a, altered])).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(
                scores, torch.arange(256).lt(128).float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@dataclass
class Witness:
    layout: tuple
    turn: int
    radius: int
    mean: np.ndarray
    std: np.ndarray
    net: nn.Module
    memory: np.ndarray
    limits: dict

    @classmethod
    def learn(cls, train, val, strand, seed):
        if strand is None:
            return None
        args = (strand.layout, strand.turn, strand.radius)
        data = [v for im in train if (v := describe(im, *args)) is not None]
        if len(data) < 0.9 * len(train):
            return None
        x, views, span, area = map(np.stack, zip(*data, strict=True))
        mean = x.mean(0)
        std = x.std(0).clip(1)
        net = fit(torch.from_numpy((x - mean) / std), seed)
        model = cls(
            *args,
            mean,
            std,
            net,
            views,
            {
                "span": [float(span.min()), float(span.max())],
                "area": float(np.median(area)),
            },
        )
        scores = [v for im in val if (v := model.scores(im)) is not None]
        if len(scores) < 0.8 * len(val):
            return None
        model.limits["quantiles"] = np.quantile(
            np.asarray(scores)[:, :3], [0.5, 0.75, 0.9, 0.95, 1], axis=0
        ).tolist()
        return model

    @torch.no_grad()
    def scores(self, image):
        data = describe(image, self.layout, self.turn, self.radius)
        if data is None:
            return None
        x, views, span, _ = data
        if not self.limits["span"][0] <= span <= self.limits["span"][1]:
            return None
        relation = -float(self.net(torch.from_numpy((x - self.mean) / self.std)).item())
        diff = (self.memory - views) ** 2
        global_error = diff.mean((2, 3, 4))
        local = diff.reshape(len(diff), 2, 4, 4, 4, 4, 3).mean((3, 5, 6))
        return [
            relation,
            float(global_error.min(0).max()),
            float(local.max((2, 3)).min(0).max()),
            int(global_error.min(0).argmax()),
        ]
