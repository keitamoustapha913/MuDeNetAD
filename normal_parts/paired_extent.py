"""Learn the extent of paired parts and locate missing or surplus material."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .compatibility import Compatibility
from .nested import CountNet
from .paired_profiles import profiles


def aligned(image, points, radius):
    """Favor sustained texture with dimmer flanks near the detected anchor."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    angle = np.arange(360) * np.pi / 180
    axes = np.stack([np.cos(angle), np.sin(angle)], 1).astype("f")
    sides = axes[:, ::-1] * [1, -1]
    scale = radius / 20
    origin = points[:, None, None, :2]
    grid = (
        origin
        + axes[None, :, None] * np.arange(17, 105, 4)[None, None, :, None] * scale
    )

    def read(plane, grid):
        coords = grid.reshape(-1, grid.shape[-2], 2).astype("f")
        return cv.remap(plane, coords, None, cv.INTER_LINEAR).reshape(grid.shape[:-1])

    texture = cv.blur(abs(gray - cv.blur(gray, (5, 5))), (5, 5))
    response = (gray + 4 * texture).clip(0, 255)
    strips = np.stack(
        [
            read(response, grid + sides[None, :, None] * i * scale)
            for i in [-14, -5, 0, 5, 14]
        ]
    )
    score = strips[1:4].mean(0) - 0.7 * strips[[0, 4]].mean(0)
    best = (score * np.linspace(1, 0.15, strips.shape[-1])).mean(-1).argmax(1)
    y, x = np.mgrid[-24:25, -10:201:2]
    grid = (
        origin
        + (
            axes[best, None, None] * x[:, :, None]
            + sides[best, None, None] * y[:, :, None]
        )
        * scale
    )
    return read(gray, grid).astype("uint8"), grid


def train(views, box, seed, steps=480):
    """Use complementary normal appearances as provisional endpoint labels."""
    codes = profiles(views)
    classifier = CountNet.discover(codes, seed)
    if classifier is None:
        return None
    kinds, margin = classifier.identify(codes)
    relation = Compatibility.learn(kinds, seed, exchangeable=True)
    if relation is None:
        return None
    valid = relation.accepts(kinds) & (margin > classifier.limit)
    if valid.mean() < 0.75:
        return None
    return train_from_labels(views, box, kinds, valid, seed, steps)


def train_from_labels(views, box, kinds, valid, seed, steps=480):
    """Distill inferred part identities into a dense endpoint predictor."""
    x, y, w, h = box
    crops = views[valid].reshape(-1, 49, 106)
    labels = kinds[valid].reshape(-1)
    difference = crops[:, y : y + h, x : x + w].mean((1, 2))
    longer = int(np.mean(difference[labels == 1]) > np.mean(difference[labels == 0]))
    ends = np.where(labels == longer, x + w, x)
    torch.manual_seed(seed)
    layers = []
    for a, b in [(1, 12), (12, 16), (16, 24)]:
        layers.extend([nn.Conv2d(a, b, (5, 3), (2, 1), padding=(2, 1)), nn.SiLU()])
    net = nn.Sequential(
        *layers,
        nn.Conv2d(24, 16, 3, padding=1),
        nn.SiLU(),
        nn.AdaptiveMaxPool2d((1, None)),
        nn.Conv2d(16, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    data = torch.from_numpy(crops[:, None]).float() / 128 - 1
    target = torch.from_numpy(np.arange(106)[None] < ends[:, None]).float()
    for i in range(steps):
        ids = torch.randint(len(data), (24,))
        batch = data[ids]
        if i % 2:
            batch = batch.flip(2)
        batch = torch.roll(batch, int(torch.randint(-5, 6, ()).item()), 2)
        batch = batch + torch.randn(len(batch), 1, 1, 1) * 0.08
        score = net(batch)[:, 0, 0]
        loss = F.binary_cross_entropy_with_logits(score[:, 12:], target[ids, 12:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def lengths(net, views):
    data = torch.from_numpy(views.reshape(-1, 1, 49, 106)).float() / 128 - 1
    scores = (
        torch.cat([net(batch)[:, 0, 0] for batch in data.split(64)])
        .numpy()
        .reshape(-1, 2, 106)
    )
    # Choose the endpoint with greatest support for one contiguous segment.
    scores = scores.clip(-5, 5)
    scores[:, :, :12] = 0
    return scores.cumsum(2).argmax(2) + 1


def adjust(views, grid, observed):
    """Fit the visible centerline and extend it through the proposed repair."""
    result = grid.copy()
    for i, stop in enumerate(observed):
        x = np.arange(15, max(23, stop - 3))
        band = views[i].astype("f")[:, x]
        y = np.arange(49) - 24
        weights = (band - np.percentile(band, 25, axis=0) - 25).clip(0, 120)
        weights[abs(y) > 18] = 0
        centers = (weights * y[:, None]).sum(0) / weights.sum(0).clip(1)
        valid = weights.sum(0) > 500
        if valid.sum() < 6:
            continue
        design = np.column_stack([np.ones(len(x)), x])
        coeff = np.linalg.lstsq(design[valid], centers[valid], rcond=None)[0]
        for _ in range(2):
            inliers = valid & (abs(design @ coeff - centers) < 2.5)
            if inliers.sum() < 6:
                break
            coeff = np.linalg.lstsq(design[inliers], centers[inliers], rcond=None)[0]
        pred = coeff[0] + coeff[1] * np.arange(grid.shape[2])
        result[i] += pred[None, :, None].clip(-18, 18) * (grid[i, 1] - grid[i, 0])[None]
    return result


@dataclass
class PairedExtent:
    net: nn.Module
    expected: np.ndarray
    tolerance: int
    box: tuple
    relation: Compatibility
    continuation: nn.Module | None = None

    @classmethod
    def learn(cls, inventory, box, images, validation, seed):
        def collect(rows):
            return np.stack(
                [
                    aligned(im, inventory.model.locate(im)[0][:2], inventory.radius)[0]
                    for im in rows
                ]
            )

        views = collect(images)
        net = train(views, box, seed)
        if net is None:
            return None
        observed = np.sort(lengths(net, collect(validation)), 1)
        typical = np.median(observed, 0).astype(int)
        gap = int(np.ptp(typical))
        tolerance = max(
            int(np.ceil(np.quantile(np.abs(observed - typical), 0.95))), gap // 4
        )
        if gap <= 2 * tolerance or typical[0] <= 15 or typical[1] >= 106:
            return None
        # Learn which local length modes co-occur from unsorted training pairs.
        distances = abs(lengths(net, views)[..., None] - typical)
        relation = Compatibility.learn(distances.argmin(-1), seed, exchangeable=True)
        if relation is None:
            return None
        return cls(net, typical, tolerance, box, relation)

    def accepts(self, observed):
        distances = abs(observed[:, None] - self.expected)
        return np.all(distances.min(1) <= self.tolerance) and self.relation.accepts(
            distances.argmin(1)
        )

    def rank_control(self, images, inventory):
        """Count compatible pairs before and after substituting the spare peak."""
        accepted = rejected = recovered = 0
        for image in images:
            points, _ = inventory.model.locate(image)
            views, _ = aligned(image, points, inventory.radius)
            pairs = lengths(self.net, views[[[0, 1], [0, 2], [1, 2]]])
            original, first, second = map(self.accepts, pairs)
            if original:
                accepted += 1
                rejected += int(not first) + int(not second)
            elif first:
                recovered += 1
        return {
            "images": len(images),
            "accepted": accepted,
            "substitutions": 2 * accepted,
            "rejected_substitutions": rejected,
            "restored_by_spare": recovered,
        }

    def explains_detail(self, image, inventory, mask):
        """Check whether a weak spare explains the alarm and restores the pair."""
        points, scores = inventory.model.locate(image)
        if len(points) != 3 or not scores[0] >= inventory.threshold > scores[1]:
            return False
        x, y = np.rint(points[2, :2]).astype(int)
        if not (0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y, x]):
            return False
        rows, cols = np.nonzero(mask)
        if np.mean(np.hypot(rows - y, cols - x) <= inventory.radius) <= 0.5:
            return False
        views, _ = aligned(image, points, inventory.radius)
        original, alternative = lengths(self.net, views[[[0, 1], [0, 2]]])
        return not self.accepts(original) and self.accepts(alternative)

    def intervals(self, observed):
        short, long = self.expected
        tol = self.tolerance
        if min(observed) < short * 0.35 or max(observed) > long + tol:
            return []
        kinds = np.where(
            abs(observed - short) <= tol,
            0,
            np.where(
                abs(observed - long) <= tol, 1, np.where(observed < short - tol, -1, 2)
            ),
        )
        if 2 in kinds or self.accepts(observed):
            return []
        repairs = []
        for i, j in [(0, 1), (1, 0)]:
            if kinds[j] == -1 and kinds[i] != -1:
                continue
            start = observed[i] if kinds[i] == -1 else short
            end = short if kinds[j] == 1 and kinds[i] == -1 else long
            repairs.append((i, start, end))
        return repairs

    def predict(self, image, points, radius, *, correct=True, accept_normal=True):
        """Return an empty mask for a confirmed normal pair and None to abstain."""
        views, grid = aligned(image, points[:2], radius)
        observed = lengths(self.net, views[None])[0]
        if accept_normal and self.accepts(observed):
            return np.zeros(image.shape[:2], bool)
        repairs = self.intervals(observed)
        if not repairs:
            return None
        return self.project(
            image.shape[:2], views, grid, observed, repairs, correct=correct
        )

    def project(self, shape, views, grid, observed, repairs, *, correct):
        if correct:
            original = grid
            grid = adjust(views, grid, observed)
            # Only replace an extrapolation from an abnormally short prefix.
            short = observed < self.expected[0] - self.tolerance
            if self.continuation is not None and short.any():
                from .continuation import predict

                offsets = predict(
                    self.continuation, views[short], observed[short], self.expected
                )
                step = original[short, 1] - original[short, 0]
                grid[short] = original[short] + offsets[:, None, :, None] * step[:, None]
        result = np.zeros(shape, "uint8")
        _, y, _, h = self.box
        top = max(0, y - h // 6)
        bottom = min(grid.shape[1] - 1, y + h + h // 6)
        for i, start, end in repairs:
            corners = grid[i, [top, top, bottom, bottom], [start, end, end, start]]
            cv.fillConvexPoly(result, np.int32(np.rint(corners)), 1)
        return result > 0
