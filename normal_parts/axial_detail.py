"""Learn expected details that extend from recurrent elongated components."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .landmark_support import field


def components(image, table, level):
    mask = field(table, image) > level
    _, labels, stats, centers = cv.connectedComponentsWithStats(mask.astype("uint8"))
    for j in np.flatnonzero(stats[1:, 4] >= 32) + 1:
        x, y, w, h, area = stats[j]
        pts = np.column_stack(np.where(labels[y : y + h, x : x + w] == j))[:, ::-1]
        eig, vec = np.linalg.eigh(np.cov(pts.T))
        if eig[1] <= eig[0] * 2:
            continue
        axis = vec[:, -1]
        ends = np.percentile((pts + [x, y] - centers[j]) @ axis, [1, 99])
        yield centers[j] + axis * ends.mean(), axis, np.ptp(ends), area


@dataclass
class Anchors:
    table: np.ndarray
    level: float
    length: float
    area: float

    @classmethod
    def learn(cls, train, table):
        scores = np.concatenate(
            [f[f > 0.5] for im in train[::20] for f in [field(table, im)]]
        )
        if not scores.size:
            return None
        level = float(np.median(scores) * 0.94)
        examples = [
            (length, area)
            for im in train[::10]
            for _, _, length, area in components(im, table, level)
        ]
        if not examples:
            return None
        lengths, areas = np.array(examples).T
        keep = areas > np.percentile(areas, 75) * 0.5
        return cls(
            table, level, float(np.median(lengths[keep])), float(np.median(areas[keep]))
        )

    def views(self, im):
        frames = []
        for center, axis, length, area in components(im, self.table, self.level):
            if not (
                0.75 * self.length < length < 1.25 * self.length
                and 0.65 * self.area < area < 1.4 * self.area
            ):
                continue
            for sign in (-1, 1):
                u = axis * sign
                v = u[::-1] * [-1, 1]
                scale = self.length / 40
                frames.append(
                    np.column_stack(
                        (
                            u * scale,
                            v * scale,
                            center + u * (length / 2 - 12 * scale) - v * 24 * scale,
                        )
                    )
                )
        if not frames:
            return np.empty((0, 48, 64, 3), np.uint8), []
        y, x = np.mgrid[:48, :64]
        grid = np.stack([x, y, np.ones_like(x)], 2).reshape(-1, 3)
        coords = (grid @ np.array(frames).transpose(0, 2, 1)).reshape(-1, 64, 2)
        return cv.remap(
            im, coords.astype("f"), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT
        ).reshape(-1, 48, 64, 3), frames


def support(views):
    """Estimate an axial trace from excess contrast relative to both sides."""
    gray = views.astype("f").mean(3)
    side = np.median(gray[:, np.r_[10:17, 32:39]], axis=1)
    contrast = gray[:, 18:31].max(1) - side
    rank = np.median(contrast[:, 16:36], 1)
    active = rank >= np.median(rank)
    ref = np.median(gray[active] - side[active, None], axis=0)
    curve = ref[23:26].mean(0)
    peak = np.median(curve[16:26])
    if peak < 8:
        return None
    cols = np.flatnonzero(curve[16:] > peak * 0.35) + 16
    if len(cols) < 8:
        return None
    end = int(cols[-1])
    good = (np.quantile(contrast[:, 16:end], 0.2, axis=1) > peak * 0.45) & (
        rank > np.median(rank)
    )
    return end, np.where(good)[0]


Y, X = np.mgrid[:48, :64].astype("f")


def distort(view, end, rng, bend):
    """Move or remove a distal fragment while keeping the rest of the crop."""
    start = rng.uniform(13, end - (end - 12) * 0.35)
    d = np.clip((X - start) / (end - start), 0, 1)
    dy = (
        rng.choice([-1, 1]) * rng.uniform(5, 19) * d ** rng.uniform(1, 2.4)
        if bend
        else np.zeros_like(d)
    )
    image = view.astype("f")
    center = 24 + rng.normal(0, 0.6)
    width = rng.uniform(2, 3.8)
    base = np.clip(width + 1 - np.abs(Y - center), 0, 1) * (X > start) * (X <= end + 1)
    background = np.median(image[np.r_[15:19, 30:34]], axis=0)
    detail = image - background[None]
    cleared = image - base[..., None] * detail
    if bend:
        warp = np.float32(Y - dy)
        shifted = cv.remap(detail * base[..., None], X, warp, cv.INTER_LINEAR)
        cleared += shifted
        target = np.maximum(base, cv.remap(base.astype("f"), X, warp, cv.INTER_LINEAR))
    else:
        target = base
    return np.uint8(np.clip(cleared, 0, 255)), target.astype("f")


def fit(views, end, indices, seed, steps=650, *, paired=False, damage=distort):
    import torch.nn.functional as F

    from .discontinuity import SurfaceNet

    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        channels = 6 if paired else 3
        net = SurfaceNet(channels=channels).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        x = np.empty((32, 48, 64, channels), np.uint8)
        y = np.zeros((32, 48, 64), "f")
        for step in range(steps):
            if step == steps * 4 // 5:
                opt.param_groups[0]["lr"] = 0.0006
            ids = np.r_[rng.integers(len(views), size=16), rng.choice(indices, 16)]
            x[:16, :, :, :3] = views[ids[:16]]
            if paired:
                x[:, :, :, 3:] = views[ids ^ 1]
            for j in range(16, 32):
                x[j, :, :, :3], y[j] = damage(views[ids[j]], end, rng, j % 2)
            pred = net(torch.from_numpy(x))
            target = F.avg_pool2d(torch.from_numpy(y), 2)
            loss = F.binary_cross_entropy_with_logits(
                pred, target, pos_weight=torch.tensor(5.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@dataclass
class AxialDetail:
    paired = False
    anchors: Anchors
    net: object
    end: int
    limits: dict
    mirror: bool = False

    @classmethod
    def learn(cls, train, val, table, seed, *, mirror=False):
        anchors = Anchors.learn(train, table)
        if anchors is None:
            return None
        views = np.concatenate([anchors.views(im)[0] for im in train])
        if not len(views):
            return None
        trace = support(views)
        if trace is None or not len(trace[1]):
            return None
        end, ids = trace
        net = fit(views, end, ids, seed, paired=cls.paired)
        model = cls(anchors, net, end, {}, mirror)
        scores = [model.best(im)[0] for im in val]
        model.limits = {str(q): float(np.quantile(scores, q)) for q in (0.9, 0.98, 1.0)}
        return model

    def inputs(self, views):
        return views

    @torch.no_grad()
    def best(self, image):
        views, frames = self.anchors.views(image)
        if not frames:
            return 0, None, None
        raw = self.net(torch.from_numpy(self.inputs(views)))
        if self.mirror:
            reflected = self.net(torch.from_numpy(self.inputs(views)).flip(1)).flip(1)
            raw = torch.minimum(raw, reflected)
        scores = raw.clamp(0, 8).sum((1, 2))
        j = int(scores.argmax())
        return float(scores[j]), cv.resize(raw[j].numpy(), (64, 48)), frames[j]

    def masks(self, image):
        score, z, affine = self.best(image)
        if z is None or score <= min(self.limits.values()):
            return {}
        out = {}
        for name, cut in (("wide", 0), ("core", 1), ("tight", 2)):
            mask = cv.warpAffine(np.float32(z > cut), affine, image.shape[1::-1]) > 0.5
            for q, limit in self.limits.items():
                if score > limit:
                    out[name + "_" + q] = mask
        return out


@dataclass
class AxialFallback:
    """Preserve inventory alarms and check the visible ends of repeated components."""

    prior: object
    detector: AxialDetail | None

    @classmethod
    def learn(cls, train, val, seed):
        from .partial_erasure import ErasureFallback

        prior = ErasureFallback.learn(train, val, seed)
        repeated = prior.prior.surplus
        if repeated is None:
            return cls(prior, None)
        detector = AxialDetail.learn(train, val, repeated.counts.mass.table, seed)
        return cls(prior, detector)

    def predict(self, image):
        if self.detector is not None:
            proposal = self.detector.masks(image).get("core_1.0")
            if proposal is not None and proposal.any():
                counts = self.prior.prior.surplus.counts
                if not counts.predict(image).any():
                    return proposal
        return self.prior.predict(image)
