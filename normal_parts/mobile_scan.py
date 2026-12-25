"""Count freely moving landmarks and check for the texture associated with them."""

from dataclasses import dataclass
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .free_space import FreeSpace
from .landmarks import peaks
from .mobile_parts import movement_region
from .moving_length import MovingLength
from .moving_types import MovingTypes


def batch(images, factor):
    h, w = images.shape[1:3]
    size = (w // factor, h // factor)
    gray = np.stack(
        [
            cv.resize(
                cv.cvtColor(im, cv.COLOR_BGR2GRAY), size, interpolation=cv.INTER_AREA
            )
            for im in images
        ]
    )
    return torch.tensor(gray, dtype=torch.float32)[:, None] / 127.5 - 1


def distances(x, points, scale, step):
    h, w = x.shape[-2:]
    yy, xx = np.mgrid[:h:step, :w:step]
    u, v = (points / scale - 0.5).transpose(2, 0, 1)[:, :, :, None, None]
    return ((xx - u) ** 2 + (yy - v) ** 2).min(1)


def train_centers(train, points, seed):
    torch.manual_seed(seed)
    x = batch(train, 5)
    d2 = distances(x, points, 5, 1)
    target = torch.tensor(np.exp(-d2 / 5), dtype=torch.float32)
    layers = []
    for i, d in enumerate([1, 1, 2, 4, 4, 2, 1]):
        layers.extend(
            [
                nn.Conv2d(12 if i else 1, 12, 3, dilation=d, padding=d, bias=False),
                nn.BatchNorm2d(12),
                nn.SiLU(),
            ]
        )
    net = nn.Sequential(*layers, nn.Conv2d(12, 1, 1)).to(
        memory_format=torch.channels_last
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for j in range(280):
        if j == 220:
            opt.param_groups[0]["lr"] = 0.001
        ids = torch.randint(len(x), (4,))
        im = x[ids] * (0.75 + 0.5 * torch.rand(4, 1, 1, 1))
        y = target[ids]
        for dim in [-1, -2]:
            if torch.rand(()) > 0.5:
                im = im.flip(dim)
                y = y.flip(dim)
        score = net(im)[:, 0]
        loss = F.binary_cross_entropy_with_logits(
            score, y, pos_weight=torch.tensor(5.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def fit_density(train, points, seed, region, radius):
    torch.manual_seed(seed)
    x = batch(train, 2)
    d2 = distances(x, points, 2, 2)
    inside = region[::4, ::4][: d2.shape[1], : d2.shape[2]]
    p = torch.tensor(
        np.argwhere(inside & (d2 > (0.75 * radius) ** 2) & (d2 < (1.95 * radius) ** 2))
    )
    q = torch.tensor(np.argwhere(inside & (d2 > (3.25 * radius) ** 2)))
    if not len(p) or not len(q):
        return None
    layers = []
    for i, d in enumerate([1, 1, 2, 2, 1]):
        layers.extend(
            [
                nn.Conv2d(8 if i else 1, 8, 3, dilation=d, bias=False),
                nn.BatchNorm2d(8),
                nn.SiLU(),
            ]
        )
    net = nn.Sequential(*layers, nn.Conv2d(8, 1, 1)).to(
        memory_format=torch.channels_last
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    x = F.pad(x, (7, 7, 7, 7))
    for j in range(500):
        if j == 400:
            opt.param_groups[0]["lr"] = 0.001
        ids = torch.cat([z[torch.randint(len(z), (128,))] for z in [p, q]])
        i, y, u = ids.T
        crop = x[
            i[:, None, None],
            0,
            2 * y[:, None, None] + torch.arange(15)[None, :, None],
            2 * u[:, None, None] + torch.arange(15)[None, None, :],
        ]
        score = net(crop[:, None]).flatten()
        loss = F.binary_cross_entropy_with_logits(
            score, (torch.arange(256) < 128).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def response(net, images, count, *, proposals=False):
    values = []
    candidates = []
    for x in batch(images, 5).split(8):
        # Undo each rotation before comparing the same rank in each view.
        fields = torch.stack(
            [net(x.rot90(i, [2, 3])).rot90(-i, [2, 3]) for i in range(4)]
        )
        v = peaks(fields[:, :, 0], count, 5)[0][:, :, -1]
        values.append(torch.stack([v[0], v.mean(0)], 1))
        if proposals:
            field = fields.mean(0)
            scores, indices = peaks(field, count + 1, 5)
            coords = np.stack(
                np.unravel_index(indices[:, 0].numpy(), field.shape[-2:])[::-1], 2
            )
            scale = np.array(images.shape[1:3][::-1]) / np.array(field.shape[-2:][::-1])
            candidates.append(np.dstack([(coords + 0.5) * scale, scores[:, 0].numpy()]))
    if proposals:
        return torch.cat(values).numpy(), np.concatenate(candidates)
    return torch.cat(values).numpy()


@torch.no_grad()
def masses(net, images, region):
    out = []
    for x in batch(images, 2).split(4):
        inside = region[::2, ::2][: x.shape[2], : x.shape[3]][7:-7, 7:-7]
        z = net(x)[:, 0][:, inside]
        out.append(torch.stack([(z > t).sum(1) for t in (0.5, 1, 1.5, 2, 2.5, 3)], 1))
    return torch.cat(out).numpy()


def stable(counts):
    avg = counts.mean(0)
    return int(
        np.argmin(
            counts.std(0) / np.where(avg > 0, avg, 1)
            + np.where(counts.min(0) > 0, 0, np.inf)
        )
    )


@dataclass
class MobileScan:
    center: nn.Module
    texture: nn.Module
    space: FreeSpace
    region: np.ndarray
    count: int
    limits: np.ndarray
    index: int
    types: MovingTypes | None = None
    length: MovingLength | None = None

    @classmethod
    def learn(cls, train, val, rows, seed):
        points = rows["train"][:, :-1, :2]
        count = points.shape[1]
        radius = float(rows["radius"]) * max(train.shape[1:3]) / 96
        with torch.random.fork_rng(devices=[]):
            region = movement_region(train, points, radius, seed)
            if region is None:
                return None
            density = fit_density(train, points, seed, region, radius)
            if density is None:
                return None
            x = masses(density, val, region)
            index = stable(x)
            if x[:, index].min() <= 0:
                return None
            center = train_centers(train, points, seed)
            space = FreeSpace.learn(
                train, SimpleNamespace(region=region, radius=radius), seed
            )
            if space is None:
                return None
            scores, proposals = response(center, val, count, proposals=True)
            limits = np.column_stack([rows["val"][:, -2, 2], scores, x[:, index]]).min(
                0
            )
            limits = np.append(limits, np.quantile(x[:, index], 0.05))
            return cls(
                center,
                density,
                space,
                region,
                count,
                limits,
                index,
                MovingTypes.learn(train, val, seed),
                MovingLength.learn(
                    train, val, rows, seed, spare_limit=float(proposals[:, -1, 2].max())
                ),
            )

    def masks(self, image, row):
        scores, proposals = response(
            self.center, image[None], self.count, proposals=True
        )
        one, avg = scores[0]
        teacher, single, rotated, density, lower = self.limits
        low = avg < rotated
        mass = (
            masses(self.texture, image[None], self.region)[0, self.index]
            if low
            else np.inf
        )
        empty = np.zeros(image.shape[:2], bool)
        flags = {
            "landmark": row[-2, 2] < teacher,
            "single": one < single,
            "rotated": low,
            "percentile": mass < lower,
            "mobile": mass < density,
        }
        kind, extra = self.types.inspect(image) if self.types else ("none", None)
        weak = flags["mobile"]
        flags["count"] = weak or kind == "missing"
        flags["unverified"] = weak or kind in ("missing", "substitution", "unverified")
        flags["inventory"] = weak or kind in ("missing", "substitution")
        area = self.space.predict(image) if any(flags.values()) else empty
        result = {key: area if flag else empty for key, flag in flags.items()}
        result["extended"] = (
            extra
            if extra is not None and not flags["inventory"]
            else result["inventory"]
        )
        lengths = {}
        if self.length is not None and not result["extended"].any():
            lengths = self.length.masks(image, row)
        for name in ("raw_axis", "individual", "length", "supported"):
            result[name] = lengths.get(name, result["extended"])
        spare = {}
        if (
            self.length is not None
            and self.length.surplus is not None
            and not result["extended"].any()
        ):
            spare = self.length.surplus.predict(image, proposals[0], self.length)
        for name in ("first_angle", "allow_overlap", "ranked"):
            result[name] = spare.get(name, result["length"])
        return result


def fit_scan(train, val, rows, seed):
    """Choose one route from the normal split without using a product identifier."""
    from .linked_scan import LinkedScan

    spatial = LinkedScan.learn(train, val, rows, seed)
    if spatial is not None:
        return "spatial", spatial
    mobile = MobileScan.learn(train, val, rows, seed)
    if mobile is not None:
        return "mobile", mobile
    return "abstain", None
