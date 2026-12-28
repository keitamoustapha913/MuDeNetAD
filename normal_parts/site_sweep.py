"""Learn small changes of direction along aligned component extensions."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import site_ribbon
from .site_bend import examples, geometry, views
from .site_route import discover_route


def bend(patch, rng):
    y, x = np.indices((16, 32), dtype="f")
    pivot = rng.uniform(0, 16)
    turn = rng.uniform(pivot + 5, 26)
    end = rng.uniform(turn + 3, 34)
    height = rng.choice([-1, 1]) * rng.uniform(2, 6)
    d = height * (
        np.clip((x - pivot) / (turn - pivot), 0, 1)
        - rng.uniform(0.5, 1.8) * np.clip((x - turn) / (end - turn), 0, 1)
    )
    d = cv.GaussianBlur(d, (7, 1), 1.25)
    return cv.remap(patch, x + 8, y + 16 - d.astype("f"), cv.INTER_LINEAR)


def tilt(patch, rng):
    """Keep the extension straight while changing its angle in the crop."""
    y, x = np.indices((16, 32), dtype="f")
    return cv.remap(
        patch, x + 8, y + 16 + x * rng.uniform(-0.12, 0.12), cv.INTER_LINEAR
    )


def features(x):
    t = torch.from_numpy(np.stack(x)).float()[:, None] / 128
    return torch.cat([t, t - nn.functional.avg_pool2d(t, (7, 1), 1, (3, 0))], 1)


def train(sets, seed, steps=300):
    normal, ends = sets
    rng = np.random.default_rng(seed)
    pos = features([bend(ends[i], rng) for i in rng.integers(len(ends), size=3000)])
    straight = [tilt(ends[i], rng) for i in rng.integers(len(ends), size=4500)]
    neg = features(np.concatenate([normal[:, 16:32, 8:40], straight]))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(2, 8, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(8, 12, 3, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(384, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            x = torch.cat(
                [
                    pos[torch.randint(len(pos), (32,))],
                    neg[torch.randint(len(neg), (96,))],
                ]
            )
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x).flatten(), (torch.arange(128) < 32).float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def score(net, patches):
    return net(features(np.asarray(patches)[:, 16:32, 8:40])).flatten().numpy()


def scores(net, patches):
    # Reflect about the extension axis in the normalized 48-pixel frame.
    x = np.asarray(patches)
    return np.minimum(score(net, x), score(net, np.roll(x[:, ::-1], 1, 1)))


def consensus(nets, patches):
    return np.mean([scores(net, patches) for net in nets], axis=0)


def reference(ends):
    strip = np.median(ends[:, 16:32, 8:40], axis=0)
    axis = strip.argmax(0)
    half = (strip.max(0) + np.median(strip, axis=0)) / 2
    width = np.median((strip > half).sum(0))
    return axis, max(1, width / 2)


def outline(patch, ref):
    axis, radius = ref
    strip = patch[16:32, 8:40]
    observed = cv.medianBlur(strip.argmax(0).astype("B")[:, None], 5).ravel()
    y = np.arange(len(strip))[:, None]
    # Include both the displaced material and the space it vacated.
    mask = np.zeros((48, 48), "f")
    mask[16:32, 8:40] = (y >= np.minimum(axis, observed) - radius) & (
        y <= np.maximum(axis, observed) + radius
    )
    return mask


def prepare(train_images, val):
    mode, pop, _ = discover_route(train_images, val)
    if mode != "stationary":
        return None
    frame = geometry(train_images, pop.count)
    if frame is None:
        return None
    held = [p for im in val for p in views(im, frame)[0]]
    if not held:
        return None
    return frame, examples(train_images, frame), held


@dataclass
class Sweep:
    frame: tuple
    nets: tuple[nn.Module, ...]
    ref: tuple
    limit: float
    head: nn.Module | None = None

    @classmethod
    def learn(cls, prepared, seed, *, learn_outline=True):
        frame, sets, held = prepared
        nets = tuple(train(sets, s) for s in (seed, seed + 1))
        limit = max(float(consensus(nets, x).max()) for x in (sets[0], held))
        ref = reference(sets[1])
        head = site_ribbon.fit(sets[1], ref, seed) if learn_outline else None
        return cls(frame, nets, ref, limit, head)

    def predict(self, im):
        patches, poses = views(im, self.frame)
        blank = np.zeros(im.shape[:2], bool)
        if not patches:
            return blank
        values = consensus(self.nets, patches)
        i = values.argmax()
        if values[i] <= self.limit:
            return blank
        mask = (
            outline(patches[i], self.ref)
            if self.head is None
            else site_ribbon.outline(self.head, patches[i])
        )
        return cv.warpAffine(mask, poses[i], im.shape[1::-1]) > 0.5

    def refine(self, im, prior):
        return prior if prior.any() else self.predict(im)
