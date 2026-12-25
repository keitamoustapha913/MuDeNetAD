"""Find distinctive movable landmarks by learning from repeated peak counts."""

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn
from torch.nn import functional as F


def descriptors(image):
    h, w = image.shape[:2]
    scale = 96 / max(h, w)
    size = tuple(max(1, round(a * scale)) for a in (w, h))
    color = cv.resize(image, size, interpolation=cv.INTER_AREA).astype("f") / 255
    gray = cv.cvtColor(color, cv.COLOR_BGR2GRAY)
    planes = []
    for width in (3, 7, 15, 29):
        window = (width, width)
        mean = cv.blur(gray, window)
        deviation = np.sqrt((cv.blur(gray**2, window) - mean**2).clip(0))
        planes.extend([cv.blur(color, window), deviation])
    return np.dstack(planes)


def peaks(fields, n, radius=3):
    pooled = F.max_pool2d(fields, 2 * radius + 1, 1, radius)
    return fields.masked_fill(fields < pooled, -torch.inf).flatten(2).topk(n)


def choose(x):
    """Select a salient population without a supplied count or object labels."""
    weights = F.normalize(torch.randn(1536, x.shape[1]))
    values, positions, scales = [], [], []
    for w in weights.split(16):
        heat = F.conv2d(x, w[:, :, None, None])
        scales.append(heat.std((0, 2, 3)))
        v, i = peaks(heat, 21)
        values.append(v)
        positions.append(i)
    v = torch.cat(values, 1)
    ids = torch.cat(positions, 1)
    # A consistent count gives a gap between even a weak last instance
    # and a strong first distractor across independent photographs.
    spread = torch.cat(scales).clamp(min=0.1)
    gap = (v[:, :, :-1].quantile(0.10, 0) - v[:, :, 1:].quantile(0.90, 0)) / spread[
        :, None
    ]
    gap[:, 0] = -torch.inf
    gap[~v[:, :, -1].isfinite().all(0)] = -torch.inf
    h, w = x.shape[-2:]
    for rank in gap.flatten().argsort(descending=True):
        channel, last = divmod(int(rank), gap.shape[1])
        if not gap[channel, last] > 0:
            break
        indices = ids[:, channel, : last + 1]
        y, u = indices // w, indices % w
        points = torch.stack([u, y], 2).float()
        drift = torch.cdist(points, points.roll(1, 0)).amin(-1)
        edge = torch.stack([u, w - 1 - u, y, h - 1 - y]).amin(0)
        if drift.median() > 3 and (edge < 3).float().mean() < 0.1:
            return weights[channel], indices
    return None


class LandmarkNet(nn.Module):
    """Discriminate recurring peaks from difficult alternatives in normal views."""

    def __init__(self, mean, scale, weight, count):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        self.register_buffer("weight", weight)
        self.count = count
        self.net = nn.Sequential(
            nn.Linear(len(weight), 32), nn.SiLU(), nn.Linear(32, 1)
        )

    @classmethod
    def learn(cls, normal, seed, steps=260):
        if len(normal) < 8:
            return None
        sample = normal[:: max(1, len(normal) // 42)][:42]
        features = torch.from_numpy(
            np.stack([descriptors(im) for im in sample])
        ).permute(0, 3, 1, 2)
        if min(features.shape[-2:]) < 7 or not torch.any(features[1:] != features[:1]):
            return None
        mean = features.mean((0, 2, 3))
        scale = features.std((0, 2, 3)).clamp_min(0.02)
        data = ((features.permute(0, 2, 3, 1) - mean) / scale).contiguous()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            chosen = choose(data.permute(0, 3, 1, 2))
            if chosen is None:
                return None
            weight, indices = chosen
            torch.manual_seed(seed)
            model = cls(mean, scale, weight, indices.shape[1])
            if not model.fit(data, indices, steps):
                return None
        return model.eval()

    def fit(self, data, indices, steps):
        # Exclude the full non-maximum suppression neighborhood from negatives.
        n, h, w, _ = data.shape
        mask = torch.zeros(n, h * w)
        mask.scatter_(1, indices, 1)
        exclude = F.max_pool2d(mask.view(n, 1, h, w), 7, 1, 3)[:, 0]
        bad = data[exclude == 0]
        if not len(bad):
            return False
        good = data.flatten(1, 2)[torch.arange(n)[:, None], indices]
        opt = torch.optim.AdamW(self.parameters(), lr=0.009)
        for _ in range(steps):
            p = good[torch.randint(n, (32,))].flatten(0, 1)
            q = bad[torch.randint(len(bad), (2048,))]
            pos = self.net(p + 0.02 * torch.randn_like(p))
            neg = self.net(q + 0.02 * torch.randn_like(q)).flatten()
            loss = (
                F.softplus(-pos).mean()
                + F.softplus(neg).mean()
                + F.softplus(neg.topk(12).values).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return True

    @torch.no_grad()
    def locate(self, image, *, linear=False, adjacent=False):
        return self.candidates(image, self.count + 1, linear=linear, adjacent=adjacent)

    @torch.no_grad()
    def candidates(self, image, count, *, linear=False, adjacent=False):
        """Expose lower-ranked peaks for checking an incomplete inventory."""
        data = (torch.from_numpy(descriptors(image)) - self.mean) / self.scale
        field = data @ self.weight if linear else self.net(data).squeeze(-1)
        v, idx = peaks(field[None, None], count, radius=1 if adjacent else 3)
        points = np.stack(np.unravel_index(idx.numpy().ravel(), field.shape)[::-1], 1)
        return (points + 0.5) * np.array(image.shape[1::-1]) / np.array(
            field.shape[::-1]
        ), v.numpy().ravel()

    def bind(self, observations, radius, *, linear=False):
        """Require one-to-one agreement with independently estimated endpoints."""
        scores = []
        distractors = []
        matched = total = 0
        for image, starts in observations:
            total += self.count
            if len(starts) != self.count:
                continue
            points, values = self.locate(image, linear=linear)
            if np.isfinite(values[-1]):
                distractors.append(values[-1])
            distance = cdist(starts, points[: self.count])
            i, j = linear_sum_assignment(distance)
            keep = (distance[i, j] < radius) & np.isfinite(values[j])
            matched += int(keep.sum())
            scores.extend(values[j[keep]])
        if not total or matched < 0.9 * total:
            return False
        self.linear = linear
        self.typical = float(np.median(scores))
        # Once the disputed landmark has typical strength, require the others
        # to exceed a strong distractor before using them to orient the axes.
        self.distractor = (
            float(np.quantile(distractors, 0.95)) if distractors else self.typical
        )
        return True

    def present(self, image, center, radius):
        points, values = self.locate(image, linear=self.linear)
        close = np.linalg.norm(points[: self.count] - center, axis=1) < radius
        return bool(np.any(close & (values[: self.count] >= self.typical)))

    def orient(self, image, lines, radius):
        """Assign distinct landmarks to candidate axes before reading their lengths."""
        if len(lines) != self.count:
            return lines
        points, values = self.locate(image, linear=self.linear)
        if np.any(values[: self.count] <= self.distractor):
            return lines
        aligned = np.asarray(lines).copy()
        ends = aligned[:, 2:].reshape(-1, 2, 2) + radius / 10
        distance = cdist(ends.reshape(-1, 2), points[: self.count]).reshape(
            self.count, 2, -1
        )
        rows, cols = linear_sum_assignment(distance.min(axis=1))
        nearest = distance[rows, :, cols]
        # An assignment outside the length of the object has no supporting
        # evidence from either end. Keep the original poses in that case.
        if (nearest.min(1) >= np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)).any():
            return lines
        flip = nearest[:, 1] < nearest[:, 0]
        aligned[flip, 2:] = aligned[flip, 2:].reshape(-1, 2, 2)[:, ::-1].reshape(-1, 4)
        return aligned
