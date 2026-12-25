"""Discover repeatable, freely placed parts from normal images alone."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .landmark_support import CenterColor, field
from .nested import CountNet

if TYPE_CHECKING:
    from .patch_search import PatchSearch


def gray_grid(image):
    shape = tuple(
        max(1, round(d * 192 / max(image.shape[:2]))) for d in image.shape[1::-1]
    )
    return cv.resize(
        cv.cvtColor(image, cv.COLOR_BGR2GRAY), shape, interpolation=cv.INTER_AREA
    ).astype("f")


def moments(gray, r):
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    kernel = (abs(np.hypot(y, x) - r) < 0.55).astype("f")
    kernel /= kernel.sum()
    mean = cv.filter2D(gray, -1, kernel)
    deviation = np.sqrt((cv.filter2D(gray * gray, -1, kernel) - mean**2).clip(0))
    return mean, deviation


def ranked(response, radius, count, shape):
    width = 2 * radius + 1
    y, x = np.where(response == cv.dilate(response, np.ones((width, width), "uint8")))
    idx = np.argsort(-response[y, x])[: count + 1]
    result = np.zeros((count + 1, 3))
    result[:, 2] = -np.inf
    result[: len(idx)] = np.stack(
        [
            (x[idx] + 0.5) * shape[1] / response.shape[1],
            (y[idx] + 0.5) * shape[0] / response.shape[0],
            response[y[idx], x[idx]],
        ],
        1,
    )
    return result


@dataclass
class RingSearch:
    outer: int
    inner: int
    sign: int
    penalty: float
    count: int

    def locate(self, im):
        gray = gray_grid(im)
        mean, dev = moments(gray, self.outer)
        center, _ = moments(gray, self.inner)
        response = self.sign * (mean - center) - self.penalty * dev
        return ranked(response, round(0.85 * self.outer), self.count, im.shape)

    @classmethod
    def learn(cls, normal):
        """Rank scale, polarity and multiplicity, then test on fresh training views."""
        if len(normal) < 32 or min(gray_grid(normal[0]).shape) < 48:
            return None
        subset = np.arange(0, len(normal), len(normal) // 24)[:24]
        views = [gray_grid(normal[i]) for i in subset]
        best = None
        high = 0.0
        means = []
        for r in range(1, 15):
            values = [moments(g, r) for g in views]
            means.append(np.stack([a for a, _ in values]))
            dev = np.stack([b for _, b in values])
            kernel = np.ones((2 * round(0.85 * r) + 1,) * 2, "uint8")
            if r < 3:
                continue
            for j in range(1, r, 2):
                for sign in [1, -1]:
                    for penalty in [0, 0.5, 1.0]:
                        z = sign * (means[-1] - means[j - 1]) - penalty * dev
                        if z.std() < 1e-5:
                            continue
                        pool = np.stack([cv.dilate(f, kernel) for f in z])
                        scores, idx = (
                            torch.from_numpy(np.where(z >= pool, z, -np.inf))
                            .flatten(1)
                            .topk(21)
                        )
                        if not scores[:, :2].isfinite().all():
                            continue
                        gap = scores[:, 1:-1].quantile(0.10, 0) - scores[
                            :, 2:
                        ].quantile(0.90, 0)
                        gap = gap * torch.arange(2, 21).sqrt() / float(z.std())
                        for rank in torch.where(gap.isfinite() & (gap > high))[0]:
                            k = int(rank) + 2
                            if gap[rank] <= high:
                                continue
                            w = z.shape[2]
                            loc = torch.stack(
                                [idx[:, :k] % w, idx[:, :k] // w], -1
                            ).float()
                            drift = torch.cdist(loc, loc.roll(1, 0)).amin(-1).median()
                            if drift > 6:
                                best = cls(r, j, sign, penalty, k)
                                high = float(gap[rank])
        if best is None:
            return None
        hold = np.setdiff1d(np.arange(len(normal)), subset)
        scores = np.stack([best.locate(normal[i])[-2:, 2] for i in hold])
        if np.isfinite(scores).all() and np.quantile(scores[:, 0], 0.1) > np.quantile(
            scores[:, 1], 0.9
        ):
            return best
        return None


class MobileCenterNet(nn.Module):
    """Learn to retain a center even when some of its appearance is hidden."""

    def __init__(self):
        super().__init__()

        def layer(i, o, d=1):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=d, dilation=d, bias=False),
                nn.BatchNorm2d(o),
                nn.SiLU(),
            )

        self.net = nn.Sequential(
            layer(1, 12),
            layer(12, 16),
            layer(16, 16, 2),
            layer(16, 16, 2),
            layer(16, 16, 2),
            layer(16, 12),
            nn.Conv2d(12, 1, 1),
        )

    def forward(self, x):
        return self.net((x[:, None] - 100) / 64)[:, 0]


def train_centers(images, points, seed, augment=True):
    """Distill provisional centers using both local and randomly placed crops."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MobileCenterNet().to(memory_format=torch.channels_last)
    ims = np.stack([gray_grid(im) for im in images])
    h, w = ims.shape[1:]
    pts = points * np.array([w / images.shape[2], h / images.shape[1]]) - 0.5
    rows = []
    targets = []
    v, u = np.mgrid[:48, :48]
    for im, ps in zip(ims, pts, strict=True):
        for p in list(ps) + [rng.uniform([24, 24], [w - 24, h - 24]) for _ in ps]:
            x, y = (
                (p + rng.uniform(-10, 10, 2) - 24)
                .round()
                .astype(int)
                .clip(0, [w - 48, h - 48])
            )
            rows.append(im[y : y + 48, x : x + 48])
            d = (u + x - ps[:, 0, None, None]) ** 2 + (
                v + y - ps[:, 1, None, None]
            ) ** 2
            targets.append(np.exp(-d.min(0) / 4))
    x = torch.from_numpy(np.stack(rows))
    t = torch.tensor(np.stack(targets), dtype=torch.float32)
    y, u = torch.meshgrid(torch.arange(48), torch.arange(48), indexing="ij")
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for i in range(420):
        if i == 335:
            opt.param_groups[0]["lr"] = 0.001
        ids = torch.randint(len(x), (24,))
        im = x[ids]
        a = t[ids]
        if augment:
            xy = torch.randint(8, 40, (2, 24, 1, 1))
            mask = (abs(u - xy[0]) < torch.randint(2, 7, (24, 1, 1))) & (
                abs(y - xy[1]) < torch.randint(2, 7, (24, 1, 1))
            )
            im = torch.where(mask, torch.rand(24, 1, 1) * 90, im)
        if i % 2:
            im, a = im.flip(1), a.flip(1)
        if i % 4 < 2:
            im, a = im.flip(2), a.flip(2)
        score = model(im * (0.8 + torch.rand(24, 1, 1) * 0.4))
        loss = F.binary_cross_entropy_with_logits(
            score, a, pos_weight=torch.tensor(10.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def radial(im, row, r):
    """Rotation-invariant measurements. No coordinates enter the type model."""
    angle = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    axes = np.stack([np.cos(angle), np.sin(angle)], -1)
    grid = (
        row[:, None, None, :2]
        + axes[None, None] * np.linspace(0, 1.8 * r, 24)[None, :, None, None]
    )
    y = (
        cv.remap(
            cv.cvtColor(im, cv.COLOR_BGR2GRAY),
            grid.astype("f").reshape(-1, len(axes), 2),
            None,
            cv.INTER_LINEAR,
        )
        .reshape(len(row), 24, -1)
        .astype("f")
    )
    return np.hstack([y.mean(2), y.std(2)])


def envelope(scores, points, radius):
    """Estimate the shared movement region from the component cloud and background."""
    size = max(1, round(0.25 * radius))
    kernel = np.ones((2 * size + 1,) * 2, "uint8")
    _, labels = cv.connectedComponents(cv.erode(np.uint8(scores > 0.4), kernel))
    x, y = points.reshape(-1, 2).astype(int).T
    votes = np.bincount(labels[y, x])
    if len(votes) < 2 or max(votes[1:]) < 0.8 * len(x):
        return None
    inside = labels == votes[1:].argmax() + 1
    support = cv.dilate(np.uint8(inside), kernel)
    hull = cv.convexHull(cv.findNonZero(support))
    return cv.fillConvexPoly(np.zeros_like(support), hull, 1) > 0


def movement_region(train, points, radius, seed):
    bg = np.median(train[:: max(1, len(train) // 72)], axis=0).astype("uint8")
    context = CenterColor.learn([bg] * len(train), points, radius, seed)
    return envelope(context.scores(bg), points, radius)


@dataclass
class MobileInventory:
    landmarks: object
    search: "RingSearch | PatchSearch"
    network: MobileCenterNet
    types: CountNet | None
    radius: float
    region: np.ndarray
    table: np.ndarray
    primary_floor: float
    floor: float
    ceiling: float
    texture: tuple | None = None
    checked: bool = False
    shortage_consensus: bool = True
    completion: object | None = None
    midpoint_control: bool = False
    aligned_types: bool = False
    registered_surplus: object | None = None

    @classmethod
    def learn(
        cls,
        inventory,
        train,
        validation,
        seed,
        *,
        augment=True,
        checked=False,
        patch_search=False,
        aligned_surplus=False,
    ):
        if inventory.fixed:
            return None
        if patch_search:
            from .patch_search import PatchSearch

            search = PatchSearch.learn(train)
        else:
            search = RingSearch.learn(train)
        if search is None:
            return None
        k = search.count
        points = np.stack([search.locate(im)[:k, :2] for im in train])
        radius = search.outer * max(train[0].shape[:2]) / 192
        region = movement_region(train, points, radius, seed)
        if region is None:
            return None
        material = CenterColor.learn(train, points, radius, seed)
        net = train_centers(train, points, seed, augment)
        primary = np.array([inventory.model.locate(im)[1][-2] for im in validation])
        floor = primary.min() - 0.1 * primary.std()
        model = cls(
            inventory.model,
            search,
            net,
            None,
            radius,
            region,
            material.table(),
            float(floor),
            0.0,
            0.0,
        )
        scores = np.stack([model.locate(im)[-2:, 2] for im in validation])
        if not np.isfinite(scores).all() or scores[:, 0].min() <= scores[:, 1].max():
            return None
        model.floor = float(scores[:, 1].max())
        model.ceiling = float(scores[:, 0].min())
        if aligned_surplus:
            from .aligned_types import AlignedTypes

            model.aligned_types = True
            model.completion = AlignedTypes.learn(
                model, train, validation, seed, surplus=True
            )
            if model.completion is None:
                return None
        else:
            codes = np.stack([radial(im, model.locate(im)[:k], radius) for im in train])
            model.types = CountNet.discover(codes, seed)
            if model.types is None:
                return None
        if checked:
            model.checked = True
            energy = np.stack([model.energy(im, model.locate(im)) for im in validation])
            typical = np.median(energy, axis=0)
            variation = np.quantile(np.abs(energy / typical.clip(1) - 1), 0.9, axis=0)
            if np.any(typical > 0):
                index = int(np.argmin(np.where(typical > 0, variation, np.inf)))
                model.texture = (
                    index,
                    typical[index] * (1 - 0.5 / inventory.model.count),
                )
        return model

    def energy(self, im, peaks):
        """Measure residual texture outside the compact objects and the border."""
        width = 2 * round(self.radius) + 1
        zone = cv.erode(np.uint8(self.region), np.ones((width, width), "uint8"))
        for x, y, _ in peaks[: self.search.count]:
            cv.circle(zone, (round(x), round(y)), round(1.5 * self.radius), 0, -1)
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
        area = []
        for width in (3, 5, 9):
            deviation = abs(gray - cv.blur(gray, (width, width)))
            area.extend(
                np.count_nonzero(zone & (deviation > level))
                for level in (8, 12, 16, 20, 25, 32, 40)
            )
        return np.array(area)

    def reliable_types(self, im, parts, kinds):
        """Allow for half a grid cell of uncertainty in each center."""
        step = max(1, round(max(im.shape[:2]) / 384))
        shifts = (-step, 0, step)
        offsets = np.array([[x, y, 0] for x in shifts for y in shifts])
        features = np.stack(
            [radial(im, parts + delta, self.radius) for delta in offsets]
        )
        labels, margin = self.types.identify(features)
        if self.shortage_consensus:
            # The deficit can be stable even if individual identities are ambiguous.
            expected = self.types.expected
            original = np.bincount(kinds, minlength=len(expected)) < expected
            counts = np.eye(len(expected), dtype=int)[labels].sum(1)
            agree = ((counts < expected) == original).all(1)
        else:
            agree = (labels == kinds).all(1)
        return bool(agree.mean() >= 0.8 and np.median(margin) >= 0.5 * self.types.limit)

    @torch.no_grad()
    def locate(self, im):
        grid = gray_grid(im)
        response = self.network(torch.from_numpy(grid[None]))[0].numpy()
        return ranked(
            response, round(1.2 * self.search.outer), self.search.count, im.shape
        )

    def unoccupied(self, im):
        visible = field(self.table, im) > 0.8
        size = round(self.radius * 0.4) | 1
        mask = cv.morphologyEx(
            np.uint8(visible), cv.MORPH_CLOSE, np.ones((size, size), "uint8")
        )
        contours = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
        cv.drawContours(mask, contours, -1, 1, -1)
        return self.region & (mask == 0)

    def predict(self, im, *, typed=True):
        """One uncertain count does not establish a shortage of a specific type."""
        peaks = self.locate(im)
        primary = self.landmarks.locate(im)[1]
        k = self.search.count
        missing = peaks[-2, 2] < self.floor
        other = primary[-2] < self.primary_floor
        if self.checked:
            if other and self.texture is not None:
                index, limit = self.texture
                other = self.energy(im, peaks)[index] < limit
            if missing:
                # A rotated view can reveal a partially obscured center.
                for i in (1, 2, 3):
                    rotated = self.locate(np.rot90(im, i))
                    x, y = rotated[:, :2].astype(int).T
                    inside = np.rot90(self.region, i)[y, x]
                    if (
                        np.sum(
                            inside & (rotated[:, 2] > (self.floor + self.ceiling) / 2)
                        )
                        >= k
                    ):
                        missing = False
                        break
        if missing or other:
            return self.unoccupied(im), "missing" if missing else "missing_other"
        result = np.zeros(im.shape[:2], "uint8")
        extra = peaks[-1, 2] >= self.ceiling
        # Compare the neural and count decisions under the same spare-peak gate.
        spare = peaks[-1, 2]
        weak = (
            spare < (self.floor + self.ceiling) / 2
            if self.completion is not None or self.midpoint_control
            else spare <= self.floor
        )
        complete = typed and peaks[-2, 2] >= self.ceiling and weak
        if typed and not extra and self.completion is not None:
            if complete and self.aligned_types:
                if self.completion.shortage(im, peaks):
                    return self.unoccupied(im), "type_shortage"
                return result > 0, "none"
            if complete:
                score = self.completion.conflict(im, peaks[:k], self.radius)
                if score > self.completion.limit:
                    # Reject damaged patches whose identities change under
                    # small shifts. The neural context supplies the alarm.
                    labels, _ = self.types.identify(radial(im, peaks[:k], self.radius))
                    if self.reliable_types(im, peaks[:k], labels):
                        return self.unoccupied(im), "type_shortage"
            return result > 0, "none"
        if extra and self.registered_surplus is not None:
            return self.registered_surplus.predict(im, peaks)
        if extra or complete:
            parts = peaks if extra else peaks[:k]
            features = radial(im, parts, self.radius)
            kinds, margin = self.types.identify(features)
            counts = np.bincount(kinds, minlength=len(self.types.expected))
            if extra:
                for p in parts[(counts > self.types.expected)[kinds]]:
                    cv.circle(
                        result,
                        tuple(np.rint(p[:2]).astype(int)),
                        round(self.radius * 1.25),
                        1,
                        -1,
                    )
                return (result > 0) & (field(self.table, im) > 0.8), "extra"
            if (
                margin >= 0.5 * self.types.limit
                and (counts < self.types.expected).any()
                and (not self.checked or self.reliable_types(im, parts, kinds))
            ):
                return self.unoccupied(im), "type_shortage"
        return result > 0, "none"
