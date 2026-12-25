"""Discover repeated cells in foreground regions and check their individual appearance."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from .landmark_surface import parts


@dataclass
class Frame:
    center: np.ndarray
    along: np.ndarray
    across: np.ndarray
    width: float
    height: float

    @classmethod
    def locate(cls, box, focus):
        edges = np.roll(box, -1, 0) - box
        lengths = np.linalg.norm(edges, axis=1).clip(1)
        axes = edges / lengths[:, None]
        center = box.mean(0)
        i = np.argmax(axes @ (focus - center))
        j = (i + 1) % 4
        return cls(center, axes[i], axes[j], lengths[i], lengths[j])

    def grid(self, u, v):
        return (
            self.center
            + np.asarray(u)[:, None] * self.along
            + np.asarray(v)[:, None, None] * self.across
        )

    def crop(self, im, u, v):
        return cv.remap(im, np.float32(self.grid(u, v)), None, cv.INTER_LINEAR).astype(
            "f"
        )

    def paint(self, mask, left, right, top, bottom):
        corners = self.grid([left, right], [top, bottom])
        polygon = np.concatenate([corners[0], corners[1, ::-1]])
        cv.fillConvexPoly(mask, np.rint(polygon).astype("i"), 1)


def period(crops, maximum):
    curves = []
    for z in crops:
        if len(z) < maximum * 1.25:
            continue
        x = z - z.mean(0)
        curves.append([(x[d:] * x[:-d]).mean() for d in range(1, maximum + 1)])
    if not curves:
        return None
    curve = np.mean(curves, 0)
    peaks = find_peaks(curve, height=curve[0] * 0.25)[0]
    return int(peaks[curve[peaks].argmax()] + 1) if len(peaks) else None


def dimensions(images, frames, radius):
    crops = []
    gradients = []
    boundaries = []
    extent = round(radius * 1.3)
    for im, pair in zip(images, frames, strict=True):
        for f in pair:
            inner = round(f.height * 0.43)
            half = round(f.width * 0.4)
            margin = round(f.height * 0.5) + round(radius * 0.35)
            full = f.crop(
                im, np.arange(-extent, extent + 1), np.arange(-margin, margin + 1)
            )
            z = full[margin - inner : margin + inner + 1]
            crops.append(z[:, extent - half : extent + half + 1].copy())
            gradients.append(np.abs(z[:, 2:] - z[:, :-2]).mean((0, 2)))
            line = full[:, extent - half : extent + half + 1].mean((1, 2))
            boundaries.append((f.height, line[2:] - line[:-2]))
    if not crops:
        return None
    pitch = period(crops, round(radius * 0.95))
    if pitch is None or pitch < 4:
        return None
    g = np.mean(gradients, axis=0)
    x = np.arange(len(g)) - extent + 1
    left = int(x[np.argmax(g * (x < -pitch))])
    right = int(x[np.argmax(g * (x > pitch))])
    interior = (x > left + pitch / 2) & (x < right - pitch / 2)
    if not interior.any() or left >= 0 or right <= 0:
        return None
    split = int(x[np.argmax(g * interior)])
    groups = {}
    for h, d in boundaries:
        count = round(h / pitch)
        if count <= 0:
            continue
        center = len(d) // 2
        offset = np.arange(-pitch // 3, pitch // 3 + 1)
        ids = np.rint(count * pitch / 2 + offset).astype(int)
        if ids.max() >= center:
            continue
        groups.setdefault(count, []).append(d[center - ids] - d[center + ids])
    heights = {
        n: float(n * pitch / 2 + offset[np.argmax(np.mean(v, 0))])
        for n, v in groups.items()
        if len(v) >= 4
    }
    if not heights:
        return None
    return Layout(pitch, left, split, right, heights)


@dataclass
class Layout:
    pitch: int
    left: int
    split: int
    right: int
    heights: dict

    def cells(self, im, f):
        n = round(f.height / self.pitch)
        if n not in self.heights:
            return None
        u = np.linspace(self.split, self.right, 32)
        v = np.linspace(-0.4, 0.4, 12) * self.pitch
        return np.stack(
            [
                cv.resize(
                    f.crop(im, u, v + (i - (n - 1) / 2) * self.pitch),
                    (8, 3),
                    interpolation=cv.INTER_AREA,
                ).flatten()
                for i in range(n)
            ]
        )

    def paint(self, shape, f, flags, *, full=False):
        m = np.zeros(shape, "uint8")
        if full and flags.all():
            half = self.heights[len(flags)]
            f.paint(m, self.left, self.right, -half, half)
        else:
            for i in np.flatnonzero(flags):
                top = (i - len(flags) / 2) * self.pitch
                f.paint(m, self.split, self.right, top, top + self.pitch)
        return m > 0


def locate(model, im):
    boxes = list(parts(model.net, im, model.radius))
    if len(boxes) != 2:
        return []
    return [Frame.locate(b, model.centers.mean(0)) for b in boxes]


@dataclass
class CellModel:
    layout: Layout
    tree: cKDTree
    limit: float
    pairs: set | None = None

    @classmethod
    def learn(cls, model, train, val):
        frames = [locate(model, im) for im in train]
        layout = dimensions(train, frames, model.radius)
        if layout is None:
            return None

        def cells(images, views):
            for im, pair in zip(images, views, strict=True):
                for f in pair:
                    z = layout.cells(im, f)
                    if z is not None:
                        yield z

        ref = list(cells(train, frames))
        cal = list(cells(val, (locate(model, im) for im in val)))
        if not ref or not cal:
            return None
        tree = cKDTree(np.concatenate(ref))
        limit = float(tree.query(np.concatenate(cal))[0].max())
        return (
            cls(layout, tree, limit, associations(layout, train, frames))
            if limit > 0
            else None
        )


def denoiser(samples, seed):
    """Learn to restore randomly covered areas of normal cells."""
    import torch
    from torch import nn

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        z = torch.tensor(samples, dtype=torch.float32) / 255
        model = nn.Sequential(
            nn.Linear(z.shape[1], 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, z.shape[1]),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        for _ in range(650):
            target = z[torch.randint(len(z), (128,))]
            noisy = target.reshape(128, 3, 8, 3).clone()
            center = torch.randint(8, (128, 1))
            hidden = (torch.arange(8) - center).abs() <= torch.randint(1, 4, (128, 1))
            noisy = torch.where(hidden[:, None, :, None], torch.rand_like(noisy), noisy)
            loss = (model(noisy.flatten(1)) - target).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval()


def deviations(net, cells):
    import torch

    with torch.no_grad():
        guess = net(torch.tensor(cells, dtype=torch.float32) / 255).numpy() * 255
    return np.linalg.norm((cells - guess).reshape(-1, 3, 8, 3), axis=-1)


def partial(layout, f, shape, errors, flags):
    out = np.zeros(shape, "uint8")
    dx = (layout.right - layout.split) / 8
    for i in np.flatnonzero(flags):
        delta = errors[i]
        for j, k in zip(*np.where(delta > delta.max() * 0.45), strict=True):
            left = layout.split + k * dx
            top = (i - len(flags) / 2 + j / 3) * layout.pitch
            f.paint(out, left, left + dx, top, top + layout.pitch / 3)
    return out > 0


@dataclass
class RepeatSurface:
    prior: object
    cells: CellModel | None
    net: object = None
    limit: float = 0.0
    gap_limits: np.ndarray | None = None
    pairs: set | None = None

    @classmethod
    def learn(cls, train, val, seed=42):
        from .path_backdrop import PathBackdrop

        prior = PathBackdrop.learn(train, val, seed)
        if prior.bg is None:
            return cls(prior, None)
        model = prior.prior.prior.surface
        cells = CellModel.learn(model, train, val)
        if cells is None:
            return cls(prior, None)
        net = denoiser(cells.tree.data, seed)
        errors = [
            deviations(net, z).max()
            for im in val
            for f in locate(model, im)
            if (z := cells.layout.cells(im, f)) is not None
        ]
        seams = [
            d
            for im in val
            for f in locate(model, im)
            for d in gaps(cells.layout, im, f)
        ]
        limits = np.max(seams, axis=0) if seams else None
        return cls(prior, cells, net, float(max(errors)), limits, cells.pairs)

    def masks(self, im):
        out = self.sections(im)
        candidate = out["edge"]
        out["paired"] = candidate
        if (
            not self.pairs
            or not candidate.any()
            or candidate.all()
            or candidate is not out["prior"]
        ):
            return out
        scan = self.prior.prior.scan
        row = np.column_stack(scan.detector.locate(im))
        base = scan.base
        if base.links is None:
            return out
        link = base.links.inspect(
            im, row, base.scan.vacancy.threshold, repairs=base.repairs, confirm=True
        )
        if (
            link is not None
            and link[0] == "position"
            and np.array_equal(candidate, link[1])
        ):
            frames = locate(self.prior.prior.prior.surface, im)
            if attachment(self.cells.layout, im, frames) in self.pairs:
                out["paired"] = np.zeros_like(candidate)
        return out

    def sections(self, im):
        prior = self.prior.predict(im)
        out = {
            k: prior
            for k in (
                "prior",
                "cell",
                "full",
                "strong",
                "partial",
                "restored",
                "seam",
                "edge",
            )
        }
        if self.cells is None or prior.all():
            return out
        layout = self.cells.layout
        candidates = []
        for f in locate(self.prior.prior.prior.surface, im):
            z = layout.cells(im, f)
            if z is None:
                continue
            d = self.cells.tree.query(z)[0] / self.cells.limit
            if d.max() > 1:
                candidates.append((f, z, d))
        if len(candidates) != 1:
            return out
        f, z, d = candidates[0]
        flags = d > 1
        out["cell"] = layout.paint(prior.shape, f, flags)
        out["full"] = layout.paint(prior.shape, f, flags, full=True)
        if d.max() > 2 and prior.any():
            mask = layout.paint(prior.shape, f, d > 2, full=True)
            if (mask & prior).any():
                out["strong"] = out["partial"] = out["restored"] = mask
                out["seam"] = out["edge"] = mask
                if (d > 2).all():
                    out["edge"] = refine(layout, im, f, len(d))
                return out
        errors = deviations(self.net, z)
        if errors.max() > self.limit:
            out["partial"] = partial(layout, f, prior.shape, errors, flags)
            if not prior.any():
                out["restored"] = out["partial"]
        out["seam"] = out["edge"] = out["restored"]
        if (
            flags.all()
            and self.gap_limits is not None
            and any((a > self.gap_limits).any() for a in gaps(layout, im, f))
        ):
            out["seam"] = out["edge"] = out["full"]
        return out

    def predict(self, im):
        return self.masks(im)["paired"]


def gaps(layout, im, f):
    """Count low-intensity rows around the interfaces between repeated cells."""
    n = round(f.height / layout.pitch)
    if n not in layout.heights:
        return
    u = np.linspace(layout.split, layout.right, 24)
    for i in range(1, n):
        v = (
            np.arange(-layout.pitch // 2, layout.pitch // 2 + 1)
            + (i - n / 2) * layout.pitch
        )
        z = f.crop(im, u, v).reshape(len(v), 4, 6, 3).mean((2, 3))
        yield (z < 0.65 * np.median(z, axis=0)).sum(0)


def refine(layout, im, f, count):
    """Use the nearest outer edge to refine the offset of a fully changed piece."""
    half = layout.heights[count]
    margin = max(2, round(layout.pitch / 4))
    offsets = np.arange(-margin, margin + 1)
    v = np.arange(-round(half * 0.8), round(half * 0.8) + 1)
    sample = f.crop(im, layout.left + offsets, v).mean((0, 2))
    peak = np.argmax(sample[2:] - sample[:-2]) + 1
    delta = offsets[peak]
    mask = np.zeros(im.shape[:2], "uint8")
    f.paint(mask, layout.left + delta, layout.right + delta, -half, half)
    return mask > 0


def attachment(layout, im, frames):
    """Match the color just beyond each boundary to the strip farther out."""
    if len(frames) != 2:
        return None
    ids = []
    for f in frames:
        n = round(f.height / layout.pitch)
        if n not in layout.heights:
            return None
        v = np.arange(n * layout.pitch) - n * layout.pitch / 2
        far = f.crop(im, layout.right + np.arange(layout.pitch, 2 * layout.pitch), v)
        chroma = far.max(2) - far.min(2)
        color = np.median(far[chroma >= np.percentile(chroma, 90)], axis=0)
        near = f.crop(im, layout.right + np.arange(max(1, round(layout.pitch / 8))), v)
        match = np.exp(-np.linalg.norm(near - color, axis=2) / layout.pitch)
        scores = match.reshape(n, layout.pitch, -1).mean((1, 2))
        ids.append((n, int(scores.argmax())))
    return tuple(sorted(ids))


def associations(layout, images, frames):
    from collections import Counter

    counts = Counter(
        attachment(layout, im, pair) for im, pair in zip(images, frames, strict=True)
    )
    counts.pop(None, None)
    # Require reciprocal most frequent partners for the two observed indices.
    strongest = {}
    for pair, n in counts.items():
        for state in pair:
            strongest[state] = max(n, strongest.get(state, 0))
    return {
        pair
        for pair, n in counts.items()
        if n >= 2 and all(n == strongest[state] for state in pair)
    }
