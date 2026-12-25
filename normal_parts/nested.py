"""Discover countable objects inside otherwise uniform material regions."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .component_surface import ComponentSurface
from .interstitial import GapColor
from .multiplicity import MultiplicityNet


def centers(image, part, level):
    """Propose compact interiors at decreasing distance from the background."""
    saturation = cv.cvtColor(image, cv.COLOR_BGR2HSV)[:, :, 1]
    mask = np.uint8(part & (saturation > level))
    return mask_centers(mask, part)


def mask_centers(mask, part):
    """Rank the compact interiors of a foreground mask within one region."""
    width = round(np.sqrt(part.sum()) * 0.06) | 1
    mask = cv.morphologyEx(
        mask, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (width, width))
    )
    distance = cv.distanceTransform(mask, cv.DIST_L2, 5)
    regions = []
    for _ in range(10):
        _, radius, _, center = cv.minMaxLoc(distance)
        if radius < 1:
            break
        regions.append([*center, radius])
        cv.circle(distance, center, round(1.45 * radius), 0, -1)
    return np.array(regions).reshape(-1, 3)


def describe(image, regions):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    sat = cv.cvtColor(image, cv.COLOR_BGR2HSV)[:, :, 1]
    planes = np.dstack(
        [
            image,
            sat,
            gray,
            *[cv.absdiff(gray, cv.blur(gray, (s, s))) for s in (3, 7, 15)],
        ]
    )
    result = []
    for x, y, r in regions:
        x, y, r = map(int, (x, y, 0.85 * r))
        dy, dx = np.mgrid[-r : r + 1, -r : r + 1]
        keep = np.hypot(dy, dx) <= r
        values = planes[
            (y + dy[keep]).clip(0, gray.shape[0] - 1),
            (x + dx[keep]).clip(0, gray.shape[1] - 1),
        ]
        result.append(np.percentile(values, [10, 25, 50, 75, 90], axis=0).flatten())
    return np.array(result)


class CountNet(nn.Module):
    """Learn appearance classes with stable counts and confident assignments."""

    def __init__(self, width, k):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, k))

    @staticmethod
    def objective(prob):
        marginal = prob.mean((0, 1))
        count = prob.sum(1)
        # Penalize unstable inventories and ambiguous membership. Reward
        # diversity across the batch so a single class cannot win by default.
        return (
            count.var(0).sum()
            + (prob * (1 - prob)).sum(-1).mean()
            + 2 * (marginal * marginal.clamp_min(1e-8).log()).sum()
        )

    @classmethod
    def discover(cls, features, seed):
        """Keep the finest stable grouping supported by the observations."""
        for k in range(features.shape[1], 1, -1):
            model = cls.learn(features, k, seed)
            if model is not None:
                return model
        return None

    @classmethod
    def learn(cls, features, k, seed):
        torch.manual_seed(seed)
        model = cls(features.shape[-1], k)
        model.mean = features.mean((0, 1))
        model.scale = features.std((0, 1)).clip(0.5)
        x = torch.tensor((features - model.mean) / model.scale, dtype=torch.float32)
        opt = torch.optim.AdamW(model.parameters(), lr=0.008)
        for _ in range(800):
            batch = x[torch.randint(len(x), (64,))]
            prob = model.net(batch + 0.05 * torch.randn_like(batch)).softmax(-1)
            loss = cls.objective(prob)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        types, margin = model.identify(features)
        counts = np.eye(k, dtype=int)[types].sum(1)
        model.expected = np.median(counts, 0)
        if model.expected.min() < 1 or (counts == model.expected).all(1).mean() < 0.95:
            return None
        model.limit = np.quantile(margin, 0.10)
        return model

    @torch.no_grad()
    def identify(self, features):
        x = torch.tensor((features - self.mean) / self.scale, dtype=torch.float32)
        logits = self.net(x)
        top = logits.topk(2).values
        return logits.argmax(-1).numpy(), (top[..., 0] - top[..., 1]).amin(-1).numpy()


class NestedInventory:
    @classmethod
    def discover(cls, images, part, level, seed):
        rows = [centers(im, part, level) for im in images]
        radius = np.zeros((len(rows), 11))
        for i, row in enumerate(rows):
            radius[i, : len(row)] = row[:, 2]
        multiplicity = MultiplicityNet.learn(radius, seed)
        if multiplicity is None or multiplicity.count < 2:
            return None
        count = multiplicity.count
        # Proposals are ranked by decreasing radius. Extra low-ranked peaks
        # need not disqualify an image with a complete leading set.
        valid = multiplicity.classify(radius)[:, :count].all(1)
        if not valid.any():
            return None
        features = np.stack(
            [
                describe(im, row[:count])
                for im, row, ok in zip(images, rows, valid)
                if ok
            ]
        )
        net = CountNet.discover(features, seed)
        if net is None:
            return None
        obj = cls()
        obj.part = part
        obj.level = level
        obj.count = count
        obj.net = net
        obj.lower = radius[valid, count - 1].min()
        obj.upper = radius[valid, 0].max()
        types = net.identify(features)[0]
        samples = [(im, row[:count]) for im, row, ok in zip(images, rows, valid) if ok]
        return obj, samples, types

    @classmethod
    def learn(cls, images, part, level, seed):
        discovered = cls.discover(images, part, level, seed)
        if discovered is None:
            return None
        obj, samples, types = discovered
        obj.surface = ComponentSurface.learn(samples, types, seed)
        obj.fit_gap(samples, types, seed)
        return obj

    def fit_gap(self, samples, types, seed, *, relative=True):
        self.gap = GapColor.learn(
            ((im, row, kinds) for (im, row), kinds in zip(samples, types)),
            seed,
            relative=relative,
        )

    def components(self, image):
        rows = centers(image, self.part, self.level)[: self.count]
        if len(rows) < self.count or rows[-1, 2] < 0.75 * self.lower:
            return
        types, _ = self.net.identify(describe(image, rows))
        return rows, types

    def patches(self, image):
        found = self.components(image)
        if found is not None:
            yield from self.surface.fields(image, *found)

    def gap_field(self, image):
        if self.gap is not None and (found := self.components(image)) is not None:
            return self.gap.field(image, *found, self.part)

    def gap_damage(self, image):
        field = self.gap_field(image)
        if field is not None:
            return self.gap.project(field, image.shape[:2])
        return np.zeros(image.shape[:2], dtype="f")

    def calibrate(self, validation):
        self.surface.calibrate(field for im in validation for field in self.patches(im))
        self.calibrate_gap(validation)

    def calibrate_gap(self, validation):
        if self.gap is not None:
            self.gap.calibrate(
                field for im in validation if (field := self.gap_field(im)) is not None
            )

    def damage(self, image):
        return self.surface.project(self.patches(image), image.shape[:2])

    def predict(self, image):
        rows = centers(image, self.part, self.level)[: self.count]
        if (
            len(rows) < self.count
            or rows[-1, 2] < self.lower
            or rows[0, 2] > self.upper
        ):
            return None
        types, margin = self.net.identify(describe(image, rows))
        if margin < self.net.limit:
            return None
        counts = np.bincount(types, minlength=len(self.net.expected))
        excess = counts[types] > self.net.expected[types]
        if not excess.any():
            return None
        if excess.all():
            return self.part
        mask = np.zeros(self.part.shape, "uint8")
        for x, y, r in rows[excess]:
            cv.circle(mask, (int(x), int(y)), round(r), 1, -1)
        return mask.astype(bool)
