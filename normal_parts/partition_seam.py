"""Learn expected appearance at boundaries discovered by material balance."""

import itertools
from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .material_partition import MaterialPartition, reduce_image


def coordinates(partition):
    rows = partition.evidence["rows"]
    cols = partition.evidence["cols"]
    bounds = np.argwhere(partition.footprints["0.005"] > 0)
    lo = bounds.min(0)
    hi = bounds.max(0) + 1
    grids = []
    groups = []
    for axis, lines, cross in [(0, rows, cols), (1, cols, rows)]:
        other = 1 - axis
        ends = [lo[other], *cross, hi[other]]
        pitch = np.median(np.diff([lo[axis], *lines, hi[axis]]))
        for line in lines:
            for a, b in itertools.pairwise(ends):
                along, across = np.meshgrid(
                    np.linspace(a, b, 64),
                    line + np.linspace(-0.5, 0.5, 96) * pitch,
                    indexing="ij",
                )
                grid = np.stack([across, along], -1)
                if axis == 0:
                    grid = grid[..., ::-1]
                grids.append(grid / np.array(partition.grid[::-1]))
                groups.append((axis, line))
    return np.float32(grids), groups


def profiles(image, grids):
    coords = grids * np.float32(image.shape[1::-1]) - 0.5
    strips = cv.remap(image, coords.reshape(-1, 96, 2), None, cv.INTER_LINEAR).reshape(
        len(grids), 64, 96, 3
    )
    return np.median(strips[:, 8:-8], 1).astype("f")


def windows(profiles):
    return np.stack([profiles[..., i : i + 32, :] for i in (0, 32, 64)], -3)


def fit(data, seed):
    torch.manual_seed(seed)
    train = torch.from_numpy(windows(data)).reshape(-1, 3, 96) / 128 - 1
    net = nn.Sequential(nn.Linear(96, 32), nn.SiLU(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(300):
        batch = train[torch.randint(len(train), (96,))]
        logits = net(batch).squeeze(-1)
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, torch.tensor([0.0, 1.0, 0.0]).expand_as(logits)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def evidence(values, direction):
    strength = values @ direction
    return strength[..., 32:64].max(-1) - np.median(
        strength[..., np.r_[0:32, 64:96]], axis=-1
    )


def peaks(values, direction):
    strength = values @ direction
    return strength[..., 32:64].argmax(-1) + 32


def extent(values, direction):
    z = values @ direction
    idx = peaks(values, direction)
    delta = np.arange(-15, 16)
    aligned = np.take_along_axis(z, idx[..., None] + delta, -1)
    ref = np.median(aligned, axis=0)
    level = (ref[:, 15] + np.median(ref[:, np.abs(delta) > 10], 1)) / 2
    return (ref > level[:, None]).sum(1).clip(1)


@dataclass
class Seam:
    grids: np.ndarray
    groups: list
    net: nn.Module
    direction: np.ndarray
    centers: np.ndarray
    widths: np.ndarray
    limits: dict

    @classmethod
    def learn(cls, part, train, val, seed):
        grid, groups = coordinates(part)
        data = np.stack([profiles(im, grid) for im in train])
        net = fit(data, seed)
        center = np.median(data, axis=(0, 1))
        difference = center[32:64] - np.median(center, 0)
        direction = difference[np.linalg.norm(difference, axis=1).argmax()]
        direction = direction / max(np.linalg.norm(direction), 1)
        centers = np.median(peaks(data, direction), axis=0)
        widths = extent(data, direction)
        obj = cls(grid, groups, net, direction, centers, widths, {})
        held = np.stack([profiles(im, grid) for im in val])
        for name, values in obj.score(np.concatenate([data, held])).items():
            obj.limits[name] = values.min(0)
        obj.limits["signed"] = np.minimum(obj.limits["network"], 0.0)
        return obj

    @torch.no_grad()
    def score(self, values):
        batch = torch.from_numpy(values[..., 32:64, :].copy()).flatten(-2) / 128 - 1
        return {
            "network": self.net(batch).squeeze(-1).numpy(),
            "contrast": evidence(values, self.direction),
        }

    def masks(self, image):
        values = profiles(image, self.grids)
        observed = peaks(values, self.direction)
        result = {}
        scores = self.score(values)
        scores["signed"] = scores["network"]
        alarms = {k: z < self.limits[k] for k, z in scores.items()}
        alarms["both"] = alarms["network"] & alarms["contrast"]
        for name, missing in alarms.items():
            for move in [False, True]:
                mask = np.zeros(image.shape[:2], "uint8")
                for i in np.flatnonzero(missing):
                    other = [
                        j
                        for j, g in enumerate(self.groups)
                        if g == self.groups[i] and not missing[j]
                    ]
                    u = self.centers[i]
                    if other and move:
                        u += np.median(observed[other] - self.centers[other])
                    a, b = (
                        np.rint(u + np.array([-0.5, 0.5]) * self.widths[i])
                        .astype(int)
                        .clip(0, 95)
                    )
                    grid = self.grids[i]
                    vertices = grid[[0, 0, -1, -1], [a, b, b, a]] * np.array(
                        image.shape[1::-1]
                    )
                    cv.fillConvexPoly(mask, np.int32(np.rint(vertices)), 1)
                result[name + ("_peer" if move else "")] = mask > 0
        return result


@dataclass
class PartitionDetector:
    material: MaterialPartition
    seam: Seam

    @classmethod
    def learn(cls, train, val, seed):
        a, b = [np.stack([reduce_image(im) for im in batch]) for batch in (train, val)]
        part = MaterialPartition.learn(a, b, seed)
        if part is None:
            return None
        return cls(part, Seam.learn(part, train, val, seed))

    def masks(self, image):
        proposals = self.material.masks(image)
        prior = proposals["0.005"]
        if prior.any():
            for mode in ("network", "contrast", "signed", "both"):
                proposals[mode] = proposals[mode + "_peer"] = prior
        else:
            proposals.update(self.seam.masks(image))
        return proposals

    def predict(self, image):
        return self.masks(image)["both_peer"]
