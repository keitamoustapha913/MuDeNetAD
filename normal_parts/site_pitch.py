"""Learn local surface damage from distorted healthy views of repeated parts."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .extent_dense import observe


def patches(im, record, span, *, independent=False):
    _, ends, axes = record
    expected, tol, _ = span.limits
    if not independent and (
        len(ends) < 2 or np.max(abs(np.sort(ends[:2]) - expected)) > tol
    ):
        return []
    result = []
    for g, n in zip(axes[:2], ends[:2]):
        if independent and np.min(abs(n - expected)) > tol:
            continue
        start = g[24, 5]
        u = (g[24, 6] - start) * 0.5
        side = g[25, 5] - start
        x = np.arange(20, 2 * (n - 5) + 1)
        if len(x) < 52:
            continue
        y = np.arange(-21, 22)
        grid = start + x[None, :, None] * u + y[:, None, None] * side
        crop = cv.remap(im, grid.astype("f"), None, cv.INTER_LINEAR)
        result.append((crop, grid))
    return result


def recenter(p):
    g = p[:, :, 1].astype("f")
    h, w = g.shape
    a = np.arange(w)
    centers = np.arange(h)[:, None]
    weight = np.maximum(g - cv.blur(g, (1, 41)), 0) ** 2
    weight[:4] = weight[-4:] = 0
    mid = (centers * weight).sum(0) / weight.sum(0).clip(1)
    valid = (mid > 6) & (mid < h - 7) & (a >= 6) & (a < w - 4)
    for _ in range(3):
        if valid.sum() < 12:
            return
        q = np.polyval(np.polyfit(a[valid], mid[valid], 1), a)
        valid &= abs(q - mid) < 4
    if min(q) < 6 or max(q) > h - 7:
        return
    coords = np.stack(
        np.broadcast_arrays(a[None], q[None] + np.arange(-14, 15)[:, None]), -1
    )
    return cv.remap(p, coords.astype("f"), None, cv.INTER_LINEAR), coords


def spacing(views):
    spectra = []
    for p in views:
        x = p[:, :, 1].astype(float)
        detail = x - cv.blur(x, (7, 1))
        spectra.append(abs(np.fft.rfft(detail, 256, axis=1)).mean(0))
    profile = np.median(spectra, axis=0)
    peak = int(profile.argmax())
    if not peak or profile[peak] < 3 * np.median(profile):
        return None
    return round(256 / peak)


def features(p):
    b, g, r = cv.split(p.astype("f"))
    return np.stack([(g - 110) / 70, (r - b) / 15, (g - 0.5 * (r + b)) / 8], 0)


def inputs(a, period):
    x = a[:, :1]
    sm = torch.nn.functional.avg_pool2d(x, (1, 7), 1, (0, 3), count_include_pad=False)
    d = x - sm
    if period is None:
        return torch.cat([a, d * 5, torch.zeros_like(d)], 1)
    diff = (d[:, :, :, period:] - d[:, :, :, :-period]).abs()
    return torch.cat(
        [
            a,
            d * 5,
            torch.nn.functional.pad(
                diff * 4, (period // 2, period - period // 2, 0, 0)
            ),
        ],
        1,
    )


def fit(views, seed, period, steps=300):
    nn = torch.nn
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        bank = torch.from_numpy(
            np.stack(
                [
                    features(a[:, x : x + 52])
                    for a in views
                    for x in range(0, a.shape[1] - 51, 12)
                ]
            )
        )
        net = nn.Sequential(
            nn.Conv2d(5, 12, (3, 7), padding=(1, 3)),
            nn.SiLU(),
            nn.Conv2d(12, 12, 3, dilation=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(12, 12, 3, dilation=4, padding=4),
            nn.SiLU(),
            nn.Conv2d(12, 8, 3, dilation=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(8, 1, 1),
        ).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        y, x = torch.meshgrid(torch.arange(29), torch.arange(52), indexing="ij")
        n = 12

        def rnd():
            return torch.rand(n, 1, 1)

        for step in range(steps):
            a = bank[torch.randint(len(bank), (n,))]
            dx = (x - 52 * rnd()) / (10 + 20 * rnd())
            dy = (y - 3 - 22 * rnd()) / (7 + 9 * rnd())
            mask = ((1 - dx**2 - dy**2) * 4).clamp(0, 1) * (rnd() > 0.3)
            mode = rnd()
            noise = nn.functional.interpolate(
                torch.randn(n, 2, 6, 9),
                size=(29, 52),
                mode="bicubic",
                align_corners=True,
            )
            grid = torch.stack(
                [(x + noise[:, 0] * 3) / 25.5 - 1, (y + noise[:, 1] * 3) / 14 - 1], -1
            )
            b = nn.functional.grid_sample(
                a, grid, padding_mode="border", align_corners=True
            )
            b[:, 0] += (rnd() - 0.5) * 0.8
            b[:, 1] += (rnd() - 0.5) * 3
            b[:, 2] += (rnd() - 0.5) * 1.5
            b = torch.where((mode < 0.3)[:, None], a[:, :, :3].mean(2, keepdim=True), b)
            inp = a + (b - a) * mask[:, None]
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(inputs(inp, period))[:, 0], mask, pos_weight=torch.tensor(2.0)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


@torch.no_grad()
def response(net, p, period):
    x = torch.from_numpy(features(p))[None]
    return cv.blur(net(inputs(x, period))[0, 0].sigmoid().numpy(), (15, 9))[4:-4, 7:-7]


def project(shape, grid, coords, field, cutoff):
    w = coords.shape[1]
    origins = grid[0, 0]
    step = grid[0, 1] - origins
    down = grid[1, 0] - origins
    slope = (coords[0, -1, 1] - coords[0, 0, 1]) / (w - 1)
    mat = np.stack([step + slope * down, down, origins + coords[0, 0, 1] * down], 1)
    m = np.pad(field, ((4, 4), (7, 7)), mode="edge")
    return cv.warpAffine(m, mat, shape[::-1]) > cutoff


def centered(im, span):
    for p, g in patches(im, observe(im, span.dense), span):
        result = recenter(p)
        if result is not None:
            yield result[0], result[1], g


def supported(coords):
    # The outer four rows are padding for the scoring region.
    return coords[4, :, 1].min() >= 0 and coords[-5, :, 1].max() <= 42


def localize(shape, g, coords, field, period):
    cutoff = 0.4
    peak = np.unravel_index(field.argmax(), field.shape)
    _, labels = cv.connectedComponents((field > cutoff).astype("B"))
    core = project(shape, g, coords, field * (labels == labels[peak]), cutoff)
    # A boundary peak may represent a defect continuing outside the sampled band.
    if min(peak[0], field.shape[0] - 1 - peak[0]) < period:
        r = round(period / 2)
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        return core, cv.dilate(core.astype("B"), kernel) > 0
    return core, core


@dataclass
class Pitch:
    span: object
    net: object
    period: int
    limit: float
    control: object
    baseline: float
    names = ("pitch_control", "pitch_core", "pitch_margin")

    @classmethod
    def learn(cls, span, train, val, seed):
        if span is None:
            return None
        views = [p for im in train[::3] for p, _, _ in centered(im, span)]
        if len(views) < 16:
            return None
        period = spacing(views)
        if period is None or not 2 <= period < 52:
            return None
        validation = [
            p for im in val for p, coords, _ in centered(im, span) if supported(coords)
        ]
        if len(validation) < 16:
            return None

        def calibrated(lag):
            net = fit(views, seed, lag)
            high = max(float(response(net, p, lag).max()) for p in validation)
            return net, max(0.4, high)

        net, limit = calibrated(period)
        control, baseline = calibrated(None)
        return cls(span, net, period, limit, control, baseline)

    def options(self, im, prior):
        if prior.any():
            return [prior] * len(self.names)
        out = [prior.copy() for _ in self.names]
        for p, coords, g in centered(im, self.span):
            if not supported(coords):
                continue
            for index, net, lag, limit in (
                (0, self.control, None, self.baseline),
                (1, self.net, self.period, self.limit),
            ):
                field = response(net, p, lag)
                if field.max() <= limit:
                    continue
                core, margin = localize(prior.shape, g, coords, field, self.period)
                if index:
                    out[1] |= core
                out[2 * index] |= margin
        return out
