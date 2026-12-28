"""Inspect a learned span and its terminal surfaces independently of colour."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .bridge import Bridge, ends, measure
from .constellation import chroma
from .linked import sample_strip
from .strip import StripNet


def strip(im, boxes, b):
    if len(boxes) != 2:
        return None
    left = boxes[0][0] + boxes[0][2]
    right = boxes[1][0]
    if right - left < b.gap * 0.7:
        return None
    mask, _, color = measure(im, boxes, b.cut)
    if (
        mask.sum() < b.width * (right - left) * 0.5
        or mask.sum() > b.thick * (right - left) * 1.3
    ):
        return None
    row = sample_strip(im[:, left:right], mask, color, max(2, round(b.width * 0.4)))
    if row is None:
        return None
    path, z = row
    return left, path, np.rint(z * 255).astype("uint8")


def split_span(im, boxes, b, *, tapered=False):
    if len(boxes) != 2:
        return None
    left = boxes[0][0] + boxes[0][2]
    right = boxes[1][0]
    if right - left < b.gap * 0.75:
        return None
    mask = cv.morphologyEx(
        np.uint8(chroma(im[:, left:right]) > b.cut / 2),
        cv.MORPH_OPEN,
        np.ones((3, 3), "uint8"),
    )
    _, l, stats, _ = cv.connectedComponentsWithStats(mask)
    pieces = sorted(
        (int(s[0]), int(s[0] + s[2] - 1), i + 1)
        for i, s in enumerate(stats[1:])
        if s[2] > b.width * 2
    )
    if len(pieces) != 2:
        return None
    (start, a, i), (z, end, j) = pieces
    if start > b.width or end < right - left - b.width or a - z > (right - left) * 0.25:
        return None
    y, x = np.nonzero(l == i)
    u, v = np.nonzero(l == j)
    p = np.median(y[x >= a - b.width * 0.5])
    q = np.median(u[v <= z + b.width * 0.5])
    if abs(p - q) > b.pitch * 1.5:
        return None
    result = np.zeros(im.shape[:2], "uint8")
    x0, x1 = sorted((a, z))
    pad = round(b.width * 0.45)
    if tapered and z - a > 2 * b.width:
        half = b.width / 2
        u = np.arange(max(0, a - pad), min(right - left, z + pad + 1))
        center = np.interp(u, [a, z], [p, q])
        result[:, left + u] = abs(np.arange(len(result))[:, None] - center) <= half
        return result > 0
    lo = max(0, round(min(p, q) - b.width * 0.55))
    hi = round(max(p, q) + b.width * 0.55)
    result[lo : hi + 1, left + x0 - pad : left + x1 + pad + 1] = 1
    return result > 0


def texture(im, width):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f") / 255
    fields = []
    for k in (round(width * 0.6), round(width * 1.5), round(width * 3)):
        u = cv.blur(g, (k, k))
        fields.extend(
            [
                u,
                cv.blur(g * g, (k, k)) - u * u,
                cv.erode(g, np.ones((k, k), "uint8")),
                cv.dilate(g, np.ones((k, k), "uint8")),
            ]
        )
    return np.dstack(fields)


def train_texture(b, train, seed):
    samples = []
    rng = np.random.default_rng(seed)
    for image in train[::3]:
        im = b.orient(image)
        boxes = ends(im, b.cut)
        if len(boxes) != 2:
            continue
        f = texture(im, b.width)
        y, x = np.indices(im.shape[:2])
        margin = round(b.width)
        core = np.zeros(x.shape, bool)
        for i, (l, t, w, h) in enumerate(boxes):
            dx = x - l if i else l + w - x
            core |= (
                (dx > margin)
                & (dx < b.depth - margin)
                & (y > t + margin)
                & (y < t + h - margin)
            )
        bg = (y < margin * 2) | (y >= len(y) - margin * 2)
        if core.any() and bg.any():
            samples.append(
                [v[rng.integers(len(v), size=384)] for v in (f[bg], f[core])]
            )
    if not samples:
        return None
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.tensor(np.concatenate(samples, axis=1))
        mu = x.mean((0, 1))
        sd = x.std((0, 1)).clamp_min(0.001)
        x = (x - mu) / sd
        net = nn.Sequential(nn.Linear(x.size(-1), 24), nn.SiLU(), nn.Linear(24, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(400):
            pred = net(x[:, torch.randint(x.size(1), (256,))])
            loss = (
                nn.functional.softplus(pred[0]).mean()
                + nn.functional.softplus(-pred[1]).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), mu, sd


def surface_scores(im, b, model):
    net, mu, sd = model
    with torch.no_grad():
        prob = (
            net((torch.from_numpy(texture(im, b.width)) - mu) / sd).squeeze(-1).numpy()
        )
    return prob


def solids(prob, b):
    size = round(b.width * 2)
    binary = cv.morphologyEx(
        np.uint8(prob > 0), cv.MORPH_OPEN, np.ones((size, size), "uint8")
    )
    _, l, stats, _ = cv.connectedComponentsWithStats(binary)
    return [
        cv.minAreaRect(cv.findNonZero(np.uint8(l == i)))
        for i in range(1, len(stats))
        if stats[i, 4] > b.depth * b.pitch * 0.6
    ]


def loose(scores, rects, b):
    if len(rects) != 2:
        return None
    a, z = sorted(rects)
    left = round(a[0][0] + b.depth * 0.65)
    right = round(z[0][0] - b.depth * 0.65)
    if right - left < b.gap * 0.5:
        return None
    k = round(b.width * 1.2)
    binary = cv.morphologyEx(
        np.uint8(scores[:, left:right] > 0), cv.MORPH_OPEN, np.ones((k, k), "uint8")
    )
    _, l, stats, _ = cv.connectedComponentsWithStats(binary)
    if len(stats) < 2:
        return None
    i = 1 + stats[1:, 4].argmax()
    if stats[i, 4] < b.depth * b.pitch * 0.2:
        return None
    mask = np.zeros(scores.shape, "uint8")
    mask[:, left:right] = l == i
    return (
        cv.dilate(mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k + 1, k + 1))) > 0
    )


def box(shape, c, w, h, ang):
    mask = np.zeros(shape, "uint8")
    pts = cv.boxPoints((tuple(map(float, c)), (float(w), float(h)), float(ang)))
    cv.fillConvexPoly(mask, np.rint(pts).astype("int32"), 1)
    return mask > 0


def bright(im, b):
    # A continuous neutral surface can disappear from the chroma segmentation.
    k = max(3, round(b.width * 0.5))
    light = np.minimum.reduce(cv.split(im))
    m = cv.morphologyEx(np.uint8(light > 135), cv.MORPH_OPEN, np.ones((k, k), "uint8"))
    m = cv.morphologyEx(m, cv.MORPH_CLOSE, np.ones((3, k * 2 + 1), "uint8"))
    _, l, stats, _ = cv.connectedComponentsWithStats(m)
    if len(stats) < 2:
        return None
    i = 1 + stats[1:, 2].argmax()
    if stats[i, 2] > 0.7 * b.gap and stats[i, 4] > 0.5 * b.width * stats[i, 2]:
        return l == i
    return None


def terminal(im, b, rects, direction):
    if len(rects) not in (2, 3):
        return {}
    shapes = []
    spans = []
    for c, (w, h), ang in sorted(rects):
        if abs(ang) > 45:
            w, h = h, w
            ang += 90 if ang < 0 else -90
        height = b.heights[np.argmin(abs(b.heights + b.width - h))]
        if abs(w - b.depth) > b.pitch or abs(h - height) > b.pitch * 0.65:
            return {}
        spans.append(h)
        shapes.append((np.array(c) - 1, height, ang))
    if shapes[-1][0][0] - shapes[0][0][0] < b.gap:
        return {}
    depth = b.depth

    def whole(c, h, a):
        return box(im.shape[:2], c, depth, h + b.width, a)

    if len(shapes) == 3:
        return {"extra": whole(*shapes[1])}
    for j, (c, h, a) in enumerate(shapes):
        u = np.array([np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))])
        v = u[::-1] * [-1, 1]
        u *= 1 - 2 * j
        n = round(h / b.pitch)
        points = c + v * ((np.arange(n)[:, None] + 0.5) * b.pitch - h / 2)
        r = round(b.pitch * 0.3)
        yy, xx = np.mgrid[-r : r + 1, -4 * r : 5 * r]
        grid = points[:, None, None] + xx[..., None] * u + yy[..., None] * v
        tiles = cv.remap(
            im, grid.astype("f").reshape(-1, len(xx[0]), 2), None, cv.INTER_LINEAR
        ).reshape(n, -1, 9 * r, 3)
        freq = (tiles @ direction > 0.5).reshape(n, -1, 9, r).mean((1, 3))
        front = freq[:, 6:].mean(1)
        if front.mean() < 0.42:
            return {"reverse": whole(c, h, a)}
        i = front.argmin()
        if front[i] < 0.5:
            if spans[j] > h + 1.5 * b.width:
                return {"deformed": box(im.shape[:2], c, depth, spans[j], a)}
            if freq[i, 1:4].max() > 0.65:
                return {
                    "shift": box(
                        im.shape[:2],
                        points[i] + u * depth * 0.1,
                        depth * 0.73,
                        b.pitch,
                        a,
                    )
                }
            return {
                "chip": box(
                    im.shape[:2], points[i] + u * depth * 0.32, depth * 0.36, b.pitch, a
                )
            }
    return {}


def support_color(b, train):
    colors = []
    for image in train[::5]:
        im = b.orient(image)
        for x, y, w, h in ends(im, b.cut):
            colors.append(np.median(im[y : y + h, x : x + w], (0, 1)))
    if not colors:
        return None
    color = np.median(colors, 0)
    color -= color.mean()
    if np.linalg.norm(color) < 1:
        return None
    return (color / (color @ color)).astype("f")


class BridgeSurface:
    @classmethod
    def learn(cls, train, val, seed):
        b = Bridge.learn(train, val, seed)
        if b is None:
            return None
        self = cls()
        self.bridge = b
        self.model = train_texture(b, train, seed)
        if self.model is None:
            return None

        def samples(images):
            for image in images:
                im = b.orient(image)
                boxes = ends(im, b.cut)
                z = strip(im, boxes, b)
                if z is not None:
                    yield z[2]

        self.direction = support_color(b, train)
        if self.direction is None:
            return None
        with torch.random.fork_rng(devices=[]):
            self.net = StripNet.learn(seed, list(samples(train)))
        if self.net is None:
            return None
        self.net.calibrate(list(samples(val)))
        self.limit = 0
        for image in val:
            opts = self.options(image)
            for key, mask in opts.items():
                if key != "confidence":
                    self.limit = max(self.limit, int(mask.sum()))
        return self if self.limit == 0 else None

    def options(self, image):
        b = self.bridge
        im = b.orient(image)
        scores = surface_scores(im, b, self.model)
        rects = solids(scores, b)
        opts = terminal(im, b, rects, self.direction)
        pale = bright(im, b)
        if pale is not None:
            opts["pale"] = pale
        boxes = ends(im, b.cut)
        piece = loose(scores, rects, b)
        if piece is not None:
            opts["loose"] = piece
        if len(boxes) == len(rects) == 2:
            for (_, _, _, tab_height), (center, dimensions, angle) in zip(
                boxes, sorted(rects), strict=True
            ):
                w, h = dimensions
                if abs(angle) > 45:
                    angle += 90 if angle < 0 else -90
                    w, h = h, w
                expected = b.heights[np.argmin(abs(b.heights - tab_height))]
                if (
                    tab_height > expected + b.width * 0.75
                    and h > expected + 1.5 * b.width
                    and abs(w - b.depth) < b.pitch
                ):
                    opts["deformed"] = box(
                        im.shape[:2], np.array(center) - 1, b.depth, h, angle
                    )
        broken = split_span(im, boxes, b)
        if broken is not None:
            opts["split"] = broken
        row = strip(im, boxes, b)
        if row:
            left, path, obs = row
            score = np.zeros(im.shape[:2], "f")
            if self.net.localize(path, obs, score[:, left : left + len(path)]):
                opts["strip"] = score > 0
                opts["wide"] = (
                    cv.dilate(np.uint8(score > 0), np.ones((3, 5), "uint8")) > 0
                )
                values, bins = self.net.field(obs)
                margin = values - self.net.limits[bins, None]
                margin[bins < 3] -= 1.2
                opts["confidence"] = float(margin.max())
            # Reject a broad shortage only for an uninterrupted, matched pair.
            if not opts and len(rects) == 2 and not b.options(image):
                mask, points, _ = measure(im, boxes, b.cut)
                if points is not None and mask.any(axis=0).all():
                    opts["confirmed"] = np.zeros(im.shape[:2], bool)
        return {k: v.T if b.axis and k != "confidence" else v for k, v in opts.items()}

    def predict(self, image, prior):
        opts = self.options(image)
        confidence = opts.pop("confidence", 0)
        return opts.get(
            choose(opts, confidence, np.count_nonzero(prior) / prior.size), prior
        )


def choose(opts, confidence, prior, mode="full"):
    if mode in ("full", "local", "terminal"):
        for key in ("extra", "reverse", "deformed", "shift", "chip"):
            if key in opts:
                return key
    if mode in ("loose", "local", "full") and "loose" in opts:
        return "loose"
    if mode in ("pale", "local", "full") and "pale" in opts:
        return "pale"
    if mode in ("split", "local", "full") and "split" in opts:
        return "split"
    if (
        mode in ("strip", "wide", "local", "full")
        and confidence > 0.3
        and "strip" in opts
    ):
        return "strip" if mode == "strip" else "wide"
    if mode == "full" and "confirmed" in opts and 0.25 < prior < 1:
        return "confirmed"
    return None
