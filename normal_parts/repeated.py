"""Align repeated instances to a canonical local frame for defect localization."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .layout import chroma


def profile(m, row, u):
    xy = grid(row[:2], u, np.arange(-24, 25), np.arange(-16, 17))
    z = cv.remap(m, xy, None, cv.INTER_LINEAR).astype("f")
    cen = (z * np.arange(-16, 17)[:, None]).sum(0) / z.sum(0).clip(1)
    return np.float32(
        np.r_[
            u,
            row[:2] / m.shape[::-1],
            row[-2:] / 10,
            cen[4:-4:2] / 4,
            z.sum(0)[::3] / 24,
        ]
    )


class Extension(nn.Module):
    """Learn the normal direction of an extension from the visible body alone."""

    def __init__(self):
        super().__init__()
        self.nets = nn.ModuleList(
            nn.Sequential(
                nn.Linear(44, 48),
                nn.SiLU(),
                nn.Linear(48, 24),
                nn.SiLU(),
                nn.Linear(24, 1),
            )
            for _ in range(5)
        )

    @classmethod
    def learn(cls, examples, seed):
        x, y = zip(*examples)
        torch.manual_seed(seed)
        inputs = torch.tensor(np.stack(x))
        targets = torch.tensor(y, dtype=torch.float32)
        net = cls()
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(250):
            pred = torch.stack([head(inputs).flatten() for head in net.nets])
            loss = nn.functional.smooth_l1_loss(
                pred, targets.expand_as(pred), reduction="sum"
            ) / len(inputs)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return net.eval()

    @torch.no_grad()
    def infer(self, m, row, u):
        f = torch.tensor(profile(m, row, u))
        shift = torch.stack([head(f) for head in self.nets]).mean().item() / 50
        v = u + u[::-1] * [-1, 1] * shift
        return v / np.linalg.norm(v)


def pose(mask, box):
    x, y, w, h = box
    z = mask[y : y + h, x : x + w]
    n, labels, stats, centers = cv.connectedComponentsWithStats(z)
    if n == 1:
        return None
    j = 1 + stats[1:, 4].argmax()
    yy, xx = np.where(labels == j)
    center = centers[j]
    xy = np.stack([xx, yy], 1) - center
    d, v = np.linalg.eigh(xy.T @ xy / len(xy))
    u = v[:, 1]
    pos = xy @ u
    if (pos > 12).sum() < (pos < -12).sum():
        u = -u
    return np.r_[center + [x, y], u, len(xy), np.sqrt(np.maximum(d, 0))]


def grid(center, u, along, across):
    return np.float32(
        center + u * along[None, :, None] + u[::-1] * [-1, 1] * across[:, None, None]
    )


def residual(im, mask, boxes, poses):
    """Explain the dominant object and look for additional foreground support."""
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    blue, green, red = cv.split(im.astype("f"))
    rare = (np.maximum(green, blue) > red + 8) | (red > green + 20)
    active = np.uint8((gray > 52) | rare)
    best = 0
    region = None
    for (x, y, w, h), row in zip(boxes, poses):
        if row is None:
            continue
        z = active[y : y + h, x : x + w].copy()
        margin = round(min(w, h) * 0.115)
        z[:margin] = z[-margin:] = z[:, :margin] = z[:, -margin:] = 0
        z[mask[y : y + h, x : x + w] > 0] = 0
        center = row[:2] - [x, y]
        u = row[2:4]
        cv.line(
            z,
            np.rint(center - 18 * u).astype(int),
            np.rint(center + 18 * u).astype(int),
            0,
            17,
        )
        for s in [-1, 1]:
            cv.circle(z, np.rint(center + s * u * 17).astype(int), 16, 0, -1)
        for contour in cv.findContours(
            cv.dilate(z, np.ones((5, 5), "uint8")),
            cv.RETR_EXTERNAL,
            cv.CHAIN_APPROX_NONE,
        )[0]:
            if cv.contourArea(contour) < best:
                continue
            hull = cv.convexHull(contour)
            support = cv.fillConvexPoly(np.zeros_like(z), hull, 1)
            area = int((z * support).sum())
            if area <= best:
                continue
            best = area
            region = (x, y, w, h, z * support)
    return best, region


def extra_mask(im, region):
    x, y, w, h, z = region
    gray = cv.cvtColor(im[y : y + h, x : x + w], cv.COLOR_BGR2GRAY)
    spread = cv.dilate(z, np.ones((13, 13), "uint8"))
    b, g, r = cv.split(im[y : y + h, x : x + w].astype("f"))
    active = ((gray > 53) | (np.maximum(b, g) > r + 7) | (r > g + 18)) & (spread > 0)
    active[:5] = active[-5:] = active[:, :5] = active[:, -5:] = False
    m = cv.morphologyEx(np.uint8(active), cv.MORPH_CLOSE, np.ones((5, 5), "uint8"))
    out = np.zeros(im.shape[:2], "uint8")
    out[y : y + h, x : x + w] = cv.dilate(
        m, cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))
    )
    return out > 0


def strongest_axis(im, p):
    """Orient an incomplete silhouette using surviving linear contrast."""
    center = p[:2]
    angles = np.arange(360) * np.pi / 180
    vectors = np.stack([np.cos(angles), np.sin(angles)], 1)
    along = np.arange(6, 43)
    xy = center + vectors[:, None] * along[None, :, None]
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    trace = cv.remap(gray, np.float32(xy), None, cv.INTER_LINEAR).astype("f")
    side = np.maximum(np.roll(trace, 11, axis=0), np.roll(trace, -11, axis=0))
    ridge = np.clip(trace - side, 0, 120)
    response = cv.blur(ridge, (19, 1))
    response[:, :10] = 0
    response[:, -10:] = 0
    j, k = np.unravel_index(response.argmax(), response.shape)
    return vectors[j], along[k], response[j, k]


def stain(im, mask):
    b, g, r = cv.split(im.astype("f"))
    z = np.uint8((r > g * 1.7) & (r > 77) & (r > b * 1.8))
    near = cv.dilate(mask, np.ones((27, 27), "uint8"))
    return z * near


def measure(im, poses):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    a = np.arange(-14, 15) * np.pi / 180
    angles = (
        np.arctan2(poses[:, 3], poses[:, 2])[:, None, None]
        + np.array([0, np.pi])[None, :, None]
        + a[None, None, :]
    )
    u = np.stack([np.cos(angles), np.sin(angles)], -1)
    grid = (
        poses[:, None, None, None, :2]
        + u[:, :, :, None, :] * np.arange(20, 62)[None, None, None, :, None]
    )
    z = cv.remap(g, grid.reshape(-1, 42, 2).astype("f"), None, cv.INTER_LINEAR).reshape(
        len(poses), 2, len(a), 42
    )
    signal = z[:, :, 5:-5] - (z[:, :, 10:] + z[:, :, :-10]) * 0.5
    response = np.clip(signal, 0, 80)
    s = response[:, :, :, 5:32].mean(-1)
    i = s.reshape(len(poses), -1).argmax(1)
    d, k = np.unravel_index(i, s.shape[1:])
    idx = (np.arange(len(poses)), d, k)
    best = response[idx]
    return s[idx], u[np.arange(len(poses)), d, k + 5], best


def appearance(im, mask, boxes):
    poses = [pose(mask, box) for box in boxes]
    mass, region = residual(im, mask, boxes, poses)
    rows = np.array([p for p in poses if p is not None])
    if not len(rows):
        return None
    contrast, axes, _profile = measure(im, rows)
    color = stain(im, mask)
    _, labels, stats, _ = cv.connectedComponentsWithStats(color)
    area = stats[1:, 4].max(initial=0)
    c = chroma(im)
    width = []
    for row, u in zip(rows, axes):
        xy = grid(row[:2], u, np.arange(-30, 31), np.arange(-18, 19))
        heights = (cv.remap(c, xy, None, cv.INTER_LINEAR) > 92).sum(0)
        width.append(
            [np.sort(heights[:20])[-4:].mean(), np.sort(heights[-20:])[-4:].mean()]
        )
    return rows, contrast, axes, np.array(width), area, labels, stats, mass, region


class LocalSupport:
    """Canonical support learned by pooling corresponding rotated foregrounds."""

    @classmethod
    def learn(cls, normal, anchor, axes, seed):
        from .layout import mass_features

        self = cls()
        crops = []
        examples = []
        for im in normal[:: max(1, len(normal) // 100)]:
            m, b, _ = mass_features(im, anchor, axes)
            p = np.array(
                [
                    pose(m, box)
                    for box in b
                    if m[box[1] : box[1] + box[3], box[0] : box[0] + box[2]].any()
                ]
            )
            contrast, v, _ = measure(im, p)
            for row, u, value in zip(p, v, contrast):
                body = row[2:4].copy()
                if body @ u < 0:
                    body = -body
                if value > 60:
                    examples.append(
                        (profile(m, row, body), 50 * (u @ (body[::-1] * [-1, 1])))
                    )
                if value < np.median(contrast):
                    continue
                xy = grid(row[:2], u, np.arange(-32, 33), np.arange(-20, 21))
                crops.append(cv.remap(m, xy, None, cv.INTER_NEAREST))
        self.ext = Extension.learn(examples, seed)
        self.support = np.mean(crops, 0) > 0.15
        return self

    def calibrate(self, samples):
        self.min_width = np.min(np.concatenate([row[3] for row in samples]), 0) * 0.95
        self.large = max(row[0][:, 4].max() for row in samples) * 1.3
        self.extra = max(row[7] for row in samples) * 1.8
        self.stain = max(row[4] for row in samples) * 1.15
        self.length = min(row[0][:, -1].min() for row in samples) * 0.91
        self.tip = min(row[1].min() for row in samples) * 0.92

    def predict(self, im, mask, boxes):
        score = np.zeros_like(mask, "f")
        a = appearance(im, mask, boxes)
        if a is None:
            return score, []
        rows, contrast, axes, widths, area, labels, stats, mass, region = a
        if rows[:, 4].max() > self.large:
            score[thick_foreground(im, mask, rows[rows[:, 4].argmax()])] = 0.95
            return score, ["dense_foreground"]
        if mass > max(self.extra, area):
            unknown = foreign(im, region, mask, self.support)
            if unknown is not None:
                near = (
                    cv.dilate(
                        unknown.astype("uint8"),
                        cv.getStructuringElement(cv.MORPH_CROSS, (3, 3)),
                    )
                    > 0
                )
                score[unknown | (near & extra_mask(im, region))] = 0.95
                return score, ["foreign"]
            unknown = extra_mask(im, region)
            score[unknown] = 0.95
            return score, ["extra_texture"]
        if area > self.stain and (area > 100 or rows[:, -1].min() >= self.length):
            valid = stats[:, 4] >= self.stain
            valid[0] = False
            score[valid[labels]] = 0.95
            return score, ["stain"]
        j = rows[:, -1].argmin()
        if rows[j, -1] < self.length:
            p = rows[j]
            if p[-1] < 8:
                u, _, _ = strongest_axis(im, p)
                center = p[:2] - u * 15
            elif contrast[j] > self.tip or (p[5] > 5 and p[4] > 300):
                u = axes[j] if contrast[j] > self.tip else -p[2:4]
                ridge, _, power = strongest_axis(im, p)
                if power > 45:
                    u = ridge
                center = p[:2] - u * 7
            else:
                u = p[2:4]
                xy = grid(p[:2], u, np.arange(-22, 23), np.arange(-16, 17))
                support = cv.remap(mask, xy, None, cv.INTER_NEAREST).sum(0)
                if support.argmax() > 22:
                    u = -u
                xy = grid(p[:2], u, np.arange(-12, 14), np.arange(-13, 14))
                z = cv.remap(mask, xy, None, cv.INTER_NEAREST)
                mid = (z * np.arange(-13, 14)[:, None]).sum(0) / z.sum(0).clip(1)
                slope = (np.median(mid[-8:]) - np.median(mid[:6])) / 20
                u = u + u[::-1] * [-1, 1] * np.clip(slope, -0.06, 0.06)
                u = u / np.linalg.norm(u)
                center = p[:2] + u * 10
                if p[-1] > 9:
                    cv.line(
                        score,
                        np.rint(center + 21 * u).astype(int),
                        np.rint(center + 56 * u).astype(int),
                        0.95,
                        3,
                    )
            xy = grid(center, u, np.arange(-32, 33), np.arange(-20, 21))
            pts = np.rint(xy[self.support]).astype(int)
            pts = np.clip(pts, 0, np.array(im.shape[1::-1]) - 1)
            score[pts[:, 1], pts[:, 0]] = 0.95
            score = cv.morphologyEx(score, cv.MORPH_CLOSE, np.ones((3, 3), "uint8"))
            score[mask > 0] = 0
            iy, ix = np.ogrid[: mask.shape[0], : mask.shape[1]]
            longitudinal = (ix - p[0]) * u[0] + (iy - p[1]) * u[1]
            if p[-1] < 8 or contrast[j] > self.tip or (p[5] > 5 and p[4] > 300):
                score[longitudinal > (-6 if p[-1] < 8 else -14)] = 0
            else:
                score[longitudinal < 15] = 0
            if p[-1] < 8 or (p[-1] < 10 and contrast[j] > self.tip):
                score = cv.dilate(
                    score, cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))
                )
            return score, ["fragment"]
        distal = distal_response(im, rows, axes)
        confidence = np.minimum(contrast / self.tip, distal / 20)
        j = confidence.argmin()
        if confidence[j] < 1:
            u = axes[j]
            # With little tip evidence rely on the asymmetric body instead.
            if contrast[j] < self.tip and (
                contrast[j] < 10 or abs(u @ rows[j, 2:4]) < 0.993
            ):
                u = rows[j, 2:4].copy()
                if (
                    contrast[j] >= 10
                    and u @ axes[j] < 0
                    and widths[j, 1] > widths[j, 0]
                ):
                    u = -u
            if contrast[j] > 10:
                body = rows[j, 2:4]
                if body @ u < 0:
                    body = -body
                u = body
            expected = self.ext.infer(mask, rows[j], u)
            return interrupted(score, im, rows[j, :2], u, expected), ["interrupted"]

        for j in np.flatnonzero(contrast < 65):
            u = rows[j, 2:4].copy()
            if u @ axes[j] < 0:
                u = -u
            trace, strength = trace_tip(im, rows[j, :2], u)
            if strength > 27 and abs(np.median(trace[-5:]) - np.median(trace[:5])) >= 8:
                return interrupted(score, im, rows[j, :2], u), ["bent"]
        relative = widths / self.min_width
        # Perspective foreshortening can shrink an end without removing material.
        for j in np.flatnonzero(relative[:, 0] < 1.1):
            xy = grid(rows[j, :2], axes[j], np.arange(-31, -9), np.arange(-19, 20))
            z = cv.remap(im, xy, None, cv.INTER_LINEAR).astype("f")
            coverage = ((z[:, :, 2] > 110) & (z[:, :, 2] - z[:, :, 0] > 55)).sum()
            relative[j, 0] = coverage / 165
        if relative.min() < 1:
            j, end = np.unravel_index(relative.argmin(), relative.shape)
            u = axes[j]
            center = rows[j, :2] + u * (17 if end else -20)
            xy = grid(center, u, np.arange(-4, 5), np.arange(-11, 12))
            pts = np.rint(xy.reshape(-1, 2)).astype(np.int32)
            cv.fillConvexPoly(score, cv.convexHull(pts), 0.95)
            return score, ["edge_loss"]
        return score, []


def thick_foreground(im, mask, p):
    """Separate touching instances by searching for dense oriented subregions."""
    crop = cv.getRectSubPix(mask, (91, 91), tuple(p[:2].astype(float)))
    best = 0
    selected = None
    for angle in range(0, 180, 4):
        mat = cv.getRotationMatrix2D((45, 45), angle, 1)
        rot = cv.warpAffine(crop.astype("f"), mat, crop.shape[::-1])
        heat = cv.blur(rot, (41, 13))
        _, value, _, center = cv.minMaxLoc(heat)
        if value > best:
            best = value
            selected = (
                cv.invertAffineTransform(mat) @ np.r_[center, 1] - 45 + p[:2],
                angle,
            )
    center, angle = selected
    u = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    v = u[::-1] * [-1, 1]
    xy = grid(center, u, np.arange(-32, 33), np.arange(-19, 20))
    z = cv.remap(im, xy, None, cv.INTER_LINEAR).astype("f")
    occupied = z[:, :, 2] - z[:, :, 0] > 45
    stable = np.flatnonzero(occupied[:, 13:52].mean(1) > 0.8) - 19
    across = (stable[0] + stable[-1]) / 2 if len(stable) else 0
    size = max(16, np.ptp(stable) + 2) if len(stable) else 16
    center = center + v * across
    corners = cv.boxPoints((tuple(center), (47, int(size)), angle))
    return cv.fillConvexPoly(np.zeros_like(mask), np.rint(corners).astype(int), 1) > 0


def distal_response(im, rows, axes):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    xy = np.stack(
        [
            grid(p[:2], u, np.arange(19, 61), np.arange(-10, 11))
            for p, u in zip(rows, axes)
        ]
    )
    z = (
        cv.remap(gray, xy.reshape(-1, 42, 2), None, cv.INTER_LINEAR)
        .reshape(len(rows), 21, 42)
        .astype("f")
    )
    signal = (z[:, 4:-4] - (z[:, 8:] + z[:, :-8]) * 0.5).max(1)
    return signal[:, 25:34].mean(1)


def truncated(score, im, center, u):
    """Estimate the start of a missing extension from the surviving ridge."""
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    xy = grid(center, u, np.arange(20, 60), np.arange(-23, 24))
    z = cv.remap(gray, xy, None, cv.INTER_LINEAR).astype("f")
    near = z[17:30, 4:13]
    offset = np.argmax(near, 0) - 6
    ok = (near.max(0) > 60) & (abs(offset) < 5)
    if ok.sum() >= 6:
        shift = np.median(offset[ok])
        u = u + u[::-1] * [-1, 1] * shift / 34
        u = u / np.linalg.norm(u)
    bright = np.max(z[20:27], axis=0) > 60
    gaps = np.flatnonzero(cv.blur(bright.astype("f")[None], (3, 1))[0, 4:] < 0.5)
    start = 23 + gaps[0] if len(gaps) else 26
    cv.line(
        score,
        np.rint(center + start * u).astype(int),
        np.rint(center + 56 * u).astype(int),
        0.95,
        2,
    )
    return cv.dilate(score, cv.getStructuringElement(cv.MORPH_CROSS, (3, 3)))


def trace_tip(im, center, u):
    """Trace a thin ridge with a penalty on lateral motion and a free endpoint."""
    along = np.arange(22, 59)
    across = np.arange(-25, 26)
    xy = grid(center, u, along, across)
    patch = cv.remap(im, xy, None, cv.INTER_LINEAR)
    gray = cv.cvtColor(patch, cv.COLOR_BGR2GRAY).astype("f")
    signal = gray[4:-4] - 0.5 * (gray[:-8] + gray[8:])
    response = np.clip(signal / 50, 0, 1.5) - 0.48
    response[chroma(patch)[4:-4] > 88] = -1
    pos = across[4:-4]
    cost = -abs(pos) * 0.9
    path = []
    total = []
    penalty = abs(pos[:, None] - pos[None, :]) ** 2 * 0.18
    for value in response.T:
        cand = cost[:, None] - penalty
        path.append(cand.argmax(0))
        cost = cand.max(0) + value
        total.append(cost)
    end, j = np.unravel_index(np.argmax(total), np.shape(total))
    sequence = []
    for k in range(end, -1, -1):
        sequence.append(pos[j])
        j = path[k][j]
    return np.array(sequence[::-1]), np.max(total)


def interrupted(score, im, center, u, expected=None):
    if expected is None:
        expected = u
    trace, strength = trace_tip(im, center, u)
    if strength < 10 or abs(np.median(trace[-5:]) - np.median(trace[:5])) < 4:
        if strength > 7 and abs(trace[0]) < 4 and len(trace) > 8:
            xy = grid(center, u, np.arange(22, 57), np.arange(-19, 20))
            patch = cv.remap(im, xy, None, cv.INTER_LINEAR)
            z = cv.cvtColor(patch, cv.COLOR_BGR2GRAY).astype("f")
            ridge = np.uint8((z[4:-4] - (z[:-8] + z[8:]) * 0.5 > 20) & (z[4:-4] > 50))
            _, labels, stats, _ = cv.connectedComponentsWithStats(ridge)
            for k, (_, y, w, h, area) in enumerate(stats[1:], 1):
                if h < 6 or area > 150 or w < 5:
                    continue
                yy, xx = np.where(labels == k)
                if np.min(np.hypot(yy - 15, xx)) > 7:
                    continue
                keep = (abs(yy - 15) >= 2) & (xx > 5)
                pts = np.rint(xy[yy[keep] + 4, xx[keep]]).astype(int)
                pts = np.clip(pts, 0, np.array(im.shape[1::-1]) - 1)
                score[pts[:, 1], pts[:, 0]] = 0.95
        return truncated(score, im, center, expected)
    start = 22
    if strength > 3 and len(trace) >= 5:
        near = np.median(trace[:5])
        change = np.flatnonzero(abs(trace - near) > 2)
        start = 22 + len(trace)
        if len(change):
            begin = max(0, change[0] - 4)
            start = 22 + begin
            xy = (
                center
                + np.arange(start, 22 + len(trace))[:, None] * u
                + trace[begin:, None] * u[::-1] * [-1, 1]
            )
            cv.polylines(score, [np.rint(xy).astype("i")], False, 0.95, 2)
    cv.line(
        score,
        np.rint(center + min(start, 50) * expected).astype(int),
        np.rint(center + 56 * expected).astype(int),
        0.95,
        3,
    )
    return score


def foreign(im, region, mask, support):
    x, y, w, h, z = region
    patch = im[y : y + h, x : x + w]
    b, g, r = cv.split(patch.astype("f"))
    unusual = (
        (np.maximum(b, g) > r + 7)
        | ((r > g * 1.65) & (r > 55))
        | (np.minimum(b, g) > 200)
    )
    target = np.uint8(unusual & (cv.dilate(z, np.ones((13, 13), "uint8")) > 0))
    target = cv.morphologyEx(target, cv.MORPH_CLOSE, np.ones((5, 5), "uint8"))
    p = pose(target, (0, 0, w, h))
    if p is None or p[4] < 400 or p[4] > 1050 or p[-1] < 10 or p[5] > 9:
        return None
    best = None
    for sign in [1, -1]:
        u = sign * p[2:4]
        for angle in range(-12, 13, 3):
            v = cv.getRotationMatrix2D((0, 0), angle, 1)[:, :2] @ u
            xy = grid(p[:2], v, np.arange(-41, 42), np.arange(-28, 29))
            obs = cv.remap(target, xy, None, cv.INTER_NEAREST)
            _, value, _, (dx, dy) = cv.minMaxLoc(
                cv.matchTemplate(obs, support.astype("uint8"), cv.TM_CCORR_NORMED)
            )
            center = xy[dy + 20, dx + 32]
            metal = grid(center, v, np.arange(23, 54), np.arange(-3, 4))
            strength = (
                cv.remap(
                    cv.cvtColor(patch, cv.COLOR_BGR2GRAY), metal, None, cv.INTER_LINEAR
                )
                .max(0)
                .mean()
            )
            value += 0.1 * min(strength / 110, 1)
            if best is None or value > best[0]:
                best = value, center, v
    value, center, u = best
    if value < 0.82:
        return None
    center = center + [x, y]
    xy = grid(center, u, np.arange(-32, 33), np.arange(-20, 21))
    points = np.rint(xy[support]).astype("i")
    out = np.zeros_like(mask)
    points = np.clip(points, 0, np.array(mask.shape[::-1]) - 1)
    out[points[:, 1], points[:, 0]] = 1
    out = cv.morphologyEx(out, cv.MORPH_CLOSE, np.ones((3, 3), "uint8"))
    cv.line(
        out,
        np.rint(center + 19 * u).astype("i"),
        np.rint(center + 56 * u).astype("i"),
        1,
        3,
    )
    return out > 0
