"""Learn paired mobile variation from balanced appearance measurements."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .axis_correction import IntervalNet
from .axis_rank import AxisRank
from .moving_length import MovingLength, box, learn_template
from .paired_extent import adjust, lengths, train_from_labels
from .set_balance import BalanceNet, score


def encode(views):
    x = torch.nn.functional.adaptive_avg_pool2d(
        torch.from_numpy(views).float(), (16, 16)
    )
    return (x - x.mean((2, 3), keepdim=True)) / x.std((2, 3), keepdim=True).clamp_min(1)


def intervals(observed, expected, tolerance):
    """Compare possible assignments, retaining both for indistinguishable lengths."""
    targets = np.stack([expected, expected[::-1]])
    diff = np.abs(targets - observed)
    costs = diff.sum(1)
    # Prefer leaving an already normal component unchanged in a tie.
    matches = (diff <= tolerance).sum(1)
    keep = costs <= costs.min() + tolerance
    keep &= matches == matches[keep].max()
    return [
        (i, int(min(a, b)), int(max(a, b)))
        for proposal in targets[keep]
        for i, (a, b) in enumerate(zip(observed, proposal, strict=True))
        if abs(a - b) > tolerance
    ]


def outline(shape, grid, bounds, repairs):
    mask = np.zeros(shape, "uint8")
    _, y, _, h = bounds
    top = max(0, y - h // 6)
    bottom = min(grid.shape[1] - 1, y + h + h // 6)
    for i, a, b in repairs:
        a, b = np.clip([a, b], 0, grid.shape[2] - 1)
        corners = grid[i, [top, top, bottom, bottom], [a, b, b, a]]
        cv.fillConvexPoly(mask, np.int32(np.rint(corners)), 1)
    return mask > 0


@dataclass
class AxisBalance:
    pose: MovingLength
    net: BalanceNet
    bounds: tuple
    endpoint: torch.nn.Module
    expected: np.ndarray
    tolerance: int
    evidence: dict
    learned: dict
    rank: AxisRank

    @classmethod
    def learn(cls, train, val, rows, seed):
        if rows["train"].shape[1] != 3:
            return None
        radius = float(rows["radius"]) * max(train.shape[1:3]) / 96
        pose = MovingLength(learn_template(train, rows["train"], radius, seed), radius)

        def collect(images, key):
            return np.stack(
                [
                    pose.observe(im, row)[0]
                    for im, row in zip(images, rows[key], strict=True)
                ]
            )

        views = collect(train, "train")
        held = collect(val, "val")
        x = encode(views)
        y = encode(held)
        evidence = {}
        for name, shuffle in [("shuffled", True), ("normal", False)]:
            net = BalanceNet.learn(x, seed, shuffle=shuffle)
            own = net.measure(x)
            check = net.measure(y)
            evidence[name] = {
                "train_opposite": int(((own > 0).sum(1) == 1).sum()),
                "held_opposite": int(((check > 0).sum(1) == 1).sum()),
                "held_spread": float(check.sum(1).std() / check.std()),
                "limit": float(score(own, check).max()),
            }
        if evidence["normal"]["held_spread"] >= evidence["shuffled"]["held_spread"]:
            return None
        labels = (own > 0).astype(int)
        valid = labels.sum(1) == 1
        bounds = box(views, labels)
        if bounds is None or not valid.any():
            return None
        endpoint = train_from_labels(views, bounds, labels, valid, seed)
        ordered = np.sort(lengths(endpoint, held), 1)
        expected = np.median(ordered, axis=0).astype(int)
        gap = int(np.ptp(expected))
        tolerance = max(int(np.ceil(np.median(abs(ordered - expected)) * 3)), gap // 4)
        if gap <= 2 * tolerance:
            return None
        evidence.update(
            bounds=list(bounds), expected=expected.tolist(), tolerance=tolerance
        )
        train_ends = lengths(endpoint, views)
        learned = {
            name: IntervalNet.learn(train_ends, views.shape[-1], seed, context=use)
            for name, use in [("alone", False), ("joint", True)]
        }
        stable = (abs(np.sort(train_ends, 1) - expected) <= tolerance).all(1) & valid
        evidence["stable"] = int(stable.sum())
        rank = AxisRank.learn(train, rows["train"], pose, bounds[0], stable, seed)
        return cls(
            pose, net, bounds, endpoint, expected, tolerance, evidence, learned, rank
        )

    def masks(self, image, row):
        views, grid, _ = self.pose.observe(image, row)
        z = self.net.measure(encode(views[None]))[0]
        x, _, w, _ = self.bounds
        fixed = [(i, x, x + w) for i in range(len(z))] if (z > 0).sum() != 1 else []
        observed = lengths(self.endpoint, views[None])[0]
        repairs = intervals(observed, self.expected, self.tolerance)
        corrected = adjust(views, grid, observed)
        shape = image.shape[:2]
        aligned, coords = self.rank.observe(
            image, row, self.pose.radius, self.bounds[0]
        )
        predicted = lengths(self.endpoint, aligned[None])[0]
        refined = adjust(aligned, coords, predicted)
        return {
            "ranked": outline(
                shape, refined, self.bounds, self.learned["joint"].intervals(predicted)
            ),
            "ranked_match": outline(
                shape,
                refined,
                self.bounds,
                intervals(predicted, self.expected, self.tolerance),
            ),
            **{
                name: outline(shape, corrected, self.bounds, model.intervals(observed))
                for name, model in self.learned.items()
            },
            "fixed": outline(shape, grid, self.bounds, fixed),
            "matched": outline(shape, grid, self.bounds, repairs),
            "adjusted": outline(shape, corrected, self.bounds, repairs),
        }
