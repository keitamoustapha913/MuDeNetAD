"""Learn an object score from recurring inventory ranks in healthy photos."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from moving_remainder import discover, ranks
from normal_parts.motif_space import MotifSpace, gray
from normal_parts.patch_search import PatchSearch


def sample(im, parts, radius):
    g = gray(im)
    v, u = np.mgrid[-1:1:24j, -1:1:32j]
    tiles = []
    for _, length, width, center, axis, _ in parts:
        across = np.array([-axis[1], axis[0]])
        pts = (
            center
            + axis * u[..., None] * 0.65 * length
            + across * v[..., None] * 0.75 * max(width, radius * 0.5)
        )
        tile = cv.remap(
            g, pts.astype("f"), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT
        )
        tiles.append(tile)
    return np.asarray(tiles, dtype="f").reshape(-1, 1, 24, 32) / 127.5 - 1


@torch.random.fork_rng(devices=[])
def train(pos, neg, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1),
        nn.SiLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 12, 3, padding=1),
        nn.SiLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(12, 12, 3, padding=1),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d((2, 3)),
        nn.Flatten(),
        nn.Linear(72, 1),
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(350):
        x = torch.cat([group[torch.randint(len(group), (16,))] for group in (pos, neg)])
        a, b = net(x).chunk(2)
        loss = nn.functional.softplus(-a).mean() + nn.functional.softplus(b).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval()


def outline(im, space, part):
    _, length, width, center, axis, _ = part
    across = np.array([-axis[1], axis[0]])
    offsets = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    points = (
        center
        + offsets[:, 0:1] * axis * length / 2
        + offsets[:, 1:2] * across * width / 2
    )
    mask = np.zeros(im.shape[:2], "uint8")
    cv.fillConvexPoly(mask, np.rint(points).astype("i"), 1)
    bright = gray(im).astype("f") - space.avg > space.cut
    return mask.astype(bool), mask.astype(bool) & bright


class Surplus:
    @classmethod
    def learn(cls, train_images, valid):
        search = PatchSearch.learn(train_images)
        if search is None:
            return None
        obj = cls()
        obj.space = MotifSpace(search, train_images)
        samples = [obj.space.extract(im) for im in train_images]
        obj.count = discover(ranks(samples))
        if obj.count < 1:
            return None
        pos, neg = [], []
        for im, (_, parts) in zip(train_images, samples, strict=True):
            crops = sample(im, parts, obj.space.radius)
            if len(crops) >= obj.count:
                pos.extend(crops[: obj.count])
                neg.extend(crops[obj.count :])
        if not neg:
            return None
        a, b = [torch.from_numpy(np.stack(rows)) for rows in (pos, neg)]
        obj.sizes = [len(a), len(b)]
        obj.models = [train(a, b, s) for s in (42, 7)]
        obj.limits = {}
        for im in valid:
            for name, (value, _) in obj.proposals(im).items():
                obj.limits[name] = max(obj.limits.get(name, -np.inf), value)
        return obj

    @torch.no_grad()
    def proposals(self, im):
        parts = self.space.extract(im)[1]
        k = self.count
        if len(parts) <= k:
            return {}
        x = torch.from_numpy(sample(im, parts, self.space.radius))
        z = torch.stack([net(x).flatten() for net in self.models]).mean(0).numpy()
        area = np.array([p[0] for p in parts])
        out = {}
        for name, value in [
            ("area", area),
            ("net", z),
            ("weighted", area / (1 + np.exp(-z.clip(-50, 50)))),
        ]:
            i = np.argsort(-value)[k]
            out[name] = float(value[i]), parts[i]
        out["after"] = float(z[k:].max()), parts[k + int(z[k:].argmax())]
        return out

    def options(self, im):
        for name, (value, part) in self.proposals(im).items():
            if value > self.limits.get(name, np.inf):
                rect, bright = outline(im, self.space, part)
                yield name, rect
                if bright.any():
                    yield name + "_bright", bright
