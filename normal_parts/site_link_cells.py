"""Learn repeated cells from the spacing and correspondence of paired supports."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .bridge import ends


def cells(bridge, boxes, width, depth):
    """Split fragmented supports using the normal number of matching positions."""
    for side in range(2):
        group = [t for t in boxes if (t[0] + t[2] / 2 >= width / 2) == side]
        if not group:
            continue
        top = min(t[1] for t in group)
        bottom = max(t[1] + t[3] for t in group)
        left = (
            min(t[0] for t in group)
            if side
            else max(t[0] + t[2] for t in group) - depth
        )
        label = np.argmin(abs(bridge.heights - (bottom - top)))
        count = len(bridge.pairs[label])
        for j in range(count):
            cy = round((top + bottom) / 2 + (j - (count - 1) / 2) * bridge.pitch)
            yield (left, cy - round(bridge.pitch / 2), depth, round(bridge.pitch)), side


def sample(im, rect, side):
    x, y, w, h = rect
    if y < 0 or x < 0 or y + h > im.shape[0] or x + w > im.shape[1]:
        return None
    patch = im[y : y + h, x : x + w]
    return patch if side else patch[:, ::-1]


def extra_support(bridge, boxes, im, depth):
    """Reject fragments touching an outer support before extending a separate one."""
    for x, y, w, h in boxes[1:-1]:
        if w < depth * 0.75 or h < bridge.heights.min() * 0.75:
            continue
        if min(x - boxes[0][0] - boxes[0][2], boxes[-1][0] - x - w) < bridge.pitch:
            continue
        full = bridge.depth
        start = max(0, y - round(bridge.width))
        end = min(im.shape[0], y + h + round(bridge.width))
        choices = [l for l in (x, x + w - full) if 0 <= l <= im.shape[1] - full]
        if choices:
            left = max(choices, key=lambda l: im[start:end, l : l + full].mean())
            return left, start, full, end - start
    return None


def encode(patches):
    tiles = np.stack(
        [cv.resize(p, (12, 6), interpolation=cv.INTER_AREA) for p in patches]
    )
    return torch.from_numpy(tiles).float().flatten(1) / 127.5 - 1


def fit(x, seed):
    """Train a bottleneck to restore randomly hidden regions of healthy cells."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.shape[1], 64),
            nn.SiLU(),
            nn.Linear(64, 8),
            nn.SiLU(),
            nn.Linear(8, 64),
            nn.SiLU(),
            nn.Linear(64, x.shape[1]),
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(500):
            target = x[torch.randint(len(x), (128,))]
            keep = torch.rand(len(target), 1, 3, 6, 1) > 0.4
            keep = keep.expand(-1, 2, -1, -1, 2).reshape(len(target), 6, 12, 1)
            masked = target.reshape(-1, 6, 12, 3) * keep
            loss = (net(masked.flatten(1)) - target).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval()


@torch.no_grad()
def errors(net, x):
    return (net(x) - x).square().mean(1).numpy()


def strength(patch):
    return float(np.ptp(patch, axis=2).mean())


@dataclass
class LinkCells:
    depth: int
    limit: float
    net: nn.Module | None

    @classmethod
    def learn(cls, bridge, train, validation, seed, method):
        if method not in ("direct", "learned"):
            raise ValueError(f"Unknown link cell method {method}")
        groups = []
        for images in (train, validation):
            group = []
            for image in images:
                im = bridge.orient(image)
                group.append((im, ends(im, bridge.cut, bridge.response)))
            groups.append(group)
        widths = [t[2] for _, boxes in groups[0] for t in boxes]
        if not widths:
            return None
        depth = int(np.median(widths))
        samples = []
        for group in groups:
            patches = []
            for im, boxes in group:
                for rect, side in cells(bridge, boxes, im.shape[1], depth):
                    patch = sample(im, rect, side)
                    if patch is not None:
                        patches.append(patch)
            if not patches:
                return None
            samples.append(patches)
        train_patches, val_patches = samples
        if method == "direct":
            return cls(
                depth, 0.9 * min(map(strength, train_patches + val_patches)), None
            )
        x = encode(train_patches)
        net = fit(x, seed)
        limit = max(errors(net, x).max(), errors(net, encode(val_patches)).max())
        return cls(depth, float(limit), net)

    def damaged(self, bridge, im, boxes):
        candidates = []
        for rect, side in cells(bridge, boxes, im.shape[1], self.depth):
            patch = sample(im, rect, side)
            if patch is None:
                continue
            if self.net is None:
                candidates.append((self.limit - strength(patch), rect))
                continue
            # A slanted support can shift an outer cell horizontally.
            x, y, w, h = rect
            patches = [patch]
            for dx in (-h // 3, h // 3):
                shifted = sample(im, (x + dx, y, w, h), side)
                if shifted is not None:
                    patches.append(shifted)
            best = float(errors(self.net, encode(patches)).min())
            candidates.append((best - self.limit, rect))
        score, rect = max(candidates, default=(0, None))
        return rect if score > 0 else None

    def predict(self, bridge, image, prior):
        if prior.any():
            return prior
        im = bridge.orient(image)
        boxes = ends(im, bridge.cut, bridge.response)
        rect = extra_support(bridge, boxes, im, self.depth)
        if rect is None:
            rect = self.damaged(bridge, im, boxes)
        if rect is None:
            return prior
        x, y, w, h = rect
        out = np.zeros(im.shape[:2], bool)
        out[y : y + h, x : x + w] = True
        return out.T if bridge.axis else out
