"""Learn partial and whole loss of surface coverage on paired components."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import site_support as support


def profiles(items):
    return np.stack([[v[0].mean(1) for v in pair] for pair in items])


def simulate(x):
    n = len(x)
    kind = torch.randint(3, (n, 1))
    center = torch.randint(8, 56, (n, 1))
    half = 5 + torch.rand(n, 1) * 10
    local = (torch.arange(64) - center).abs() < half
    changed = (local & (kind == 1)) | (kind == 2)
    strength = 0.45 + 0.5 * torch.rand(n, 1)
    edited = x.clone()
    edited[:, 0] *= 1 - changed * strength
    return edited, changed.float(), (kind == 2).float()


class Damage(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv1d(2, 12, 7, padding=3),
            nn.SiLU(),
            nn.Conv1d(12, 16, 7, padding=3),
            nn.SiLU(),
        )
        self.rows = nn.Conv1d(16, 1, 7, padding=3)
        self.whole = nn.Linear(16, 1)

    def forward(self, x):
        z = self.encode(x)
        return self.rows(z)[:, 0], self.whole(z.mean(2))


def fit(data, seed, *, partner=True, steps=400):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.from_numpy(np.concatenate([data, data[:, ::-1]]))
        net = Damage()
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(steps):
            batch, rows, whole = simulate(x[torch.randint(len(x), (64,))])
            if not partner:
                batch[:, 1] = 0
            pred, global_pred = net(batch)
            loss = nn.functional.binary_cross_entropy_with_logits(
                pred, rows
            ) + nn.functional.binary_cross_entropy_with_logits(global_pred, whole)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def project(item, grid, shape, axis):
    _, (h, w), mat, flip = item
    a = cv.resize((grid[:, ::-1] if flip else grid).astype("f"), (w, h))
    out = (
        cv.warpAffine(
            a,
            mat,
            shape if axis else shape[::-1],
            flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
        )
        > 0.5
    )
    return out.T if axis else out


@dataclass
class PairedDamage:
    net: nn.Module
    partner: bool
    bounds: np.ndarray
    columns: np.ndarray
    limit: float

    @classmethod
    def learn(cls, train, val, seed, partner=True):
        valid = [pair for pair in train if pair]
        if len(valid) < 0.8 * len(train) or not valid:
            return None
        sizes = np.array([v[1] for pair in valid for v in pair])
        bounds = np.percentile(sizes, [1, 99], axis=0)
        profile = np.stack([v[0] for pair in valid for v in pair]).mean((0, 1))
        cols = np.flatnonzero(profile > 0.25 * profile.max())
        if not len(cols):
            return None
        model = cls(
            fit(profiles(valid), seed, partner=partner), partner, bounds, cols, 0.0
        )
        scores = [p[0] for pair in val if (p := model.score(pair)) is not None]
        if not scores or len(scores) < 0.8 * len(val):
            return None
        model.limit = max(scores)
        return model

    @torch.no_grad()
    def score(self, pair):
        if not pair or any(
            (shape < self.bounds[0] * 0.85).any()
            or (shape > self.bounds[1] * 1.15).any()
            for _, shape, _, _ in pair
        ):
            return None
        x = profiles([pair])[0]
        batch = torch.from_numpy(np.stack([x, x[::-1]]))
        if not self.partner:
            batch[:, 1] = 0
        rows, whole = self.net(batch)
        peak = nn.functional.avg_pool1d(rows.sigmoid(), 7, stride=1).amax(1)
        j = int(peak.argmax())
        return float(peak[j]), j, rows[j].numpy() > 0, bool(whole[j] > 0)

    def predict(self, pair, shape, axis, depth=None):
        found = self.score(pair)
        if found is None or found[0] <= self.limit:
            return None
        _, j, rows, whole = found
        grid = np.full((64, 64), whole)
        if whole and depth is not None:
            grid[:, round(64 * depth / pair[j][1][1]) :] = False
        if not whole:
            grid[rows, self.columns.min() : self.columns.max() + 1] = True
        return project(pair[j], grid, shape, axis) if grid.any() else None


def third(bridge, image):
    """Distinguish an extra support from two paths touching in the gap."""
    from .bridge import ends, measure
    from .site_link_cells import extra_support

    frame = bridge.orient(image)
    boxes = ends(frame, bridge.cut, bridge.response)
    if len(boxes) != 3:
        return None
    a, mid, b = boxes
    if min(mid[0] - a[0] - a[2], b[0] - mid[0] - mid[2]) < bridge.pitch:
        return None
    depth = (a[2] + b[2]) / 2
    extra = extra_support(bridge, boxes, frame, depth)
    out = np.zeros(frame.shape[:2], bool)
    if extra:
        x, y, w, h = extra
        out[y : y + h, x : x + w] = True
    else:
        mask, points, _ = measure(frame, [a, b], bridge.cut, bridge.response)
        if points is None or mask.sum() / mask.shape[1] <= bridge.thick * 1.5:
            return None
        out[:, a[0] + a[2] : b[0]] = mask
    return out.T if bridge.axis else out


def revise(row, mask, target):
    if mask is None or not mask.any():
        return row
    return (*row[:2], mask.sum(), row[3], (mask & target).sum())


def path_review(bridge, train, val, test, prior, truth, seed):
    from dataclasses import replace

    from .site_span_path import SpanPath

    path = SpanPath.learn(bridge, train, val, seed, "both")
    if path is None:
        return dict.fromkeys(("direct", "learned", "both"), prior)
    result = {}
    for mode in ("direct", "learned", "both"):
        predictor = replace(path, mode=mode, net=None if mode == "direct" else path.net)
        result[mode] = [
            row
            if row[2]
            else revise(
                row, predictor.predict(bridge, im, np.zeros(im.shape[:2], bool)), target
            )
            for row, im, target in zip(prior, test, truth, strict=True)
        ]
    return result


def surface_review(train, val, test, prior, truth, seed):
    found = support.discover(train, seed)
    names = ("single_end", "paired_end")
    if found is None:
        return dict.fromkeys((*names, "trimmed"), prior)
    groups = [
        [support.views(im, found) for im in images] for images in (train, val, test)
    ]
    depth = (
        np.median([v[1][1] for pair in groups[0] for v in pair])
        if any(groups[0])
        else None
    )
    maximum = max(support.thickness(im, found) for im in val)
    result = {}
    for name in names:
        model = PairedDamage.learn(*groups[:2], seed, partner=name == "paired_end")
        records = list(prior)
        trimmed = list(prior)
        if model is not None:
            model.limit = max(0.9, model.limit)
            for i, (pair, im, target) in enumerate(
                zip(groups[-1], test, truth, strict=True)
            ):
                if support.thickness(im, found) <= maximum:
                    records[i] = revise(
                        prior[i], model.predict(pair, im.shape[:2], found[1]), target
                    )
                    if name == "single_end":
                        trimmed[i] = revise(
                            prior[i],
                            model.predict(pair, im.shape[:2], found[1], depth),
                            target,
                        )
        if name == "single_end":
            result["trimmed"] = trimmed
        result[name] = records
    return result


METHODS = (
    "shared",
    "direct",
    "learned",
    "both",
    "single_end",
    "paired_end",
    "gray",
    "detached",
    "geometry",
    "trimmed",
    "aligned",
)


def review(bridge, train, val, test, prior, truth, seed):
    from . import site_gray_path as gray
    from .site_aligned_support import AlignedSupport
    from .site_expansion import Expansion

    result = {
        "shared": prior,
        **path_review(bridge, train, val, test, prior, truth, seed),
    }
    result.update(surface_review(train, val, test, result["both"], truth, seed))
    expansion = Expansion.learn(bridge, train)
    aligned = AlignedSupport.learn(bridge, train, val, seed)
    data = gray.samples(bridge, train, seed)
    net = gray.fit(data, seed) if data is not None else None
    limit = bridge.width**2
    if net is not None:
        for im in val:
            obs = gray.components(bridge, im, net)
            if obs is not None:
                limit = max(limit, obs[2].sum())
    trimmed = result.pop("trimmed")
    for k in ("gray", "detached", "geometry", "trimmed", "aligned"):
        result[k] = []
    for i, (im, target) in enumerate(zip(test, truth, strict=True)):
        row = result["single_end"][i]
        obs = gray.components(bridge, im, net) if net is not None else None
        spanning = obs is not None and obs[0] > 0.8
        if spanning and "missing" in bridge.options(im):
            row = revise(row, obs[1], target)
        result["gray"].append(row)
        if spanning and obs[2].sum() > limit:
            row = revise(row, obs[2], target)
        result["detached"].append(row)
        blank = np.zeros(im.shape[:2], bool)
        if expansion is not None:
            row = revise(row, expansion.predict(bridge, im, blank), target)
        row = revise(row, third(bridge, im), target)
        result["geometry"].append(row)
        if row is result["single_end"][i]:
            row = trimmed[i]
        result["trimmed"].append(row)
        if aligned is not None and not row[2]:
            row = revise(row, aligned.predict(bridge, im, blank), target)
        result["aligned"].append(row)
    return result


def extend(root, previous, bridges):
    from localization_metrics import load_mask

    from .data import load_normals, read

    results = {
        s: dict.fromkeys(METHODS, methods["shared"]) for s, methods in previous.items()
    }
    if not bridges:
        return results
    train = load_normals(root / "train/good")
    val = load_normals(root / "validation/good")
    paths = sorted(root.glob("test/*/*.png"))
    test = [read(p) for p in paths]
    truth = [
        load_mask(root, p.parent.name, p, im.shape[:2])
        if p.parent.name != "good"
        else np.zeros(im.shape[:2], bool)
        for p, im in zip(paths, test, strict=True)
    ]
    for s, bridge in bridges.items():
        results[s] = review(bridge, train, val, test, previous[s]["shared"], truth, s)
    return results
