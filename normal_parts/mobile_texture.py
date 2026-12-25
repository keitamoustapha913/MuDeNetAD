"""Learn normal textures attached to mobile landmarks and localize unexplained detail."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .discontinuity import SurfaceNet
from .mobile_finish import MobileFinish


def attachment_mask(im, primary, compact, r):
    """Propose bright textured extensions of normal landmarks for weak supervision."""
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    texture = cv.blur(abs(gray - cv.GaussianBlur(gray, (9, 9), 2)), (7, 7))
    fg = gray + texture * 6
    for p in compact:
        cv.circle(fg, tuple(np.rint(p[:2]).astype(int)), round(1.13 * r), 0, -1)
    pts = primary
    angle = np.arange(360) * np.pi / 180
    axes = np.stack([np.cos(angle), np.sin(angle)], 1).astype("f")
    dist = np.arange(1, 9, 0.1) * r
    grid = pts[:, None, None, :] + axes[None, :, None] * dist[None, :, None]
    z = cv.remap(
        fg, grid.reshape(-1, len(dist), 2).astype("f"), None, cv.INTER_LINEAR
    ).reshape(len(pts), 360, -1)
    score = z[:, :, :28].clip(0, 255).mean(2) + z[:, :, :65].clip(0, 255).mean(2) * 0.25
    best = score.argmax(1)
    out = np.zeros_like(gray, "uint8")
    for j, i in enumerate(best):
        s = pts[j]
        a = z[j, i]
        ends = np.flatnonzero(cv.blur(a[:, None], (1, 5)).ravel() < 130)
        end = dist[ends[0]] if len(ends) else dist[-1]
        if end < 2 * r:
            end = 4 * r
        cv.line(
            out,
            tuple(np.int32(s)),
            tuple(np.int32(s + axes[i] * end)),
            1,
            round(r * 1.1),
        )
        cv.circle(out, tuple(np.int32(s)), round(r * 1.2), 2, -1)
    for p in compact:
        cv.circle(out, tuple(np.rint(p[:2]).astype(int)), round(1.23 * r), 3, -1)
    return out


def features(im):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    grad = cv.absdiff(gray, cv.GaussianBlur(gray, (9, 9), 2))
    return np.stack([gray, np.uint8(np.minimum(grad.astype("f") * 4, 255))], 2), grad


def example(im, primary, compact, r):
    mask = attachment_mask(im, primary, compact, r)
    inputs, _ = features(im)
    gray = inputs[:, :, 0]
    valid = np.uint8((mask == 1) & (gray > 82))
    label = cv.morphologyEx(valid, cv.MORPH_CLOSE, np.ones((7, 7), "uint8"))
    label = cv.dilate(label, np.ones((3, 3), "uint8"))
    return np.dstack([inputs, label])


def train_texture(data, seed, steps=650):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SurfaceNet(2).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    n = 64
    points = [np.column_stack(np.where(x[:, :, 2])) for x in data]
    for step in range(steps):
        if step == int(0.8 * steps):
            opt.param_groups[0]["lr"] = 0.0007
        batch = []
        for j, (i, y, x) in enumerate(
            rng.integers(
                [len(data), data.shape[1] - n, data.shape[2] - n], size=(24, 3)
            )
        ):
            if j % 2 == 0 and len(points[i]):
                y, x = (
                    points[i][rng.integers(len(points[i]))]
                    - rng.integers(10, n - 10, 2)
                ).clip(0, [data.shape[1] - n, data.shape[2] - n])
            batch.append(data[i, y : y + n, x : x + n])
        z = torch.from_numpy(np.stack(batch)).float()
        out = model(z[:, :, :, :2] * torch.empty(24, 1, 1, 1).uniform_(0.68, 1.3))
        loss = F.binary_cross_entropy_with_logits(
            out, F.avg_pool2d(z[:, :, :, 2], 2), pos_weight=torch.tensor(2.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    return model.eval()


def strongest(mask):
    """Measure only original pixels, bridging short gaps for grouping."""
    n, labels = cv.connectedComponents(
        cv.dilate(np.uint8(mask), np.ones((9, 9), "uint8"))
    )
    counts = np.bincount(labels[mask], minlength=n)
    best = counts.argmax()
    return int(counts[best]), mask & (labels == best)


class MobileTexture:
    @classmethod
    def learn(cls, mobile, train, points, validation, radius, seed):
        if min(train[0].shape[:2]) <= 64:
            return None
        self = cls()
        self.radius = radius
        self.landmarks = mobile.landmarks
        border = round(radius)
        self.interior = (
            cv.erode(np.uint8(mobile.region), np.ones((2 * border + 1,) * 2, "uint8"))
            > 0
        )
        data = np.stack(
            [
                example(im, self.landmarks.locate(im)[0][:-1], row[:-1], radius)
                for im, row in zip(train, points, strict=True)
            ]
        )
        if not data[:, :, :, 2].any() or not self.interior.any():
            return None
        self.net = train_texture(data, seed)
        self.finish = MobileFinish.learn(
            train, data[..., 2], self.interior, validation, seed
        )
        scores = [self.score(im, mobile.locate(im)[:-1])[0] for im in validation]
        self.limit = np.quantile(scores, 0.98)
        return self

    def score(self, im, compact):
        inputs, grad = features(im)
        support = np.uint8(cv.resize(self.net.raw(inputs), grad.shape[::-1]) > 0)
        primary = self.landmarks.locate(im)[0][:-1]
        for point in np.vstack([primary, compact[:, :2]]):
            cv.circle(
                support,
                tuple(np.rint(point).astype(int)),
                round(self.radius * 1.2),
                1,
                -1,
            )
        support = cv.dilate(support, np.ones((7, 7), "uint8"))
        return strongest(self.interior & (support == 0) & (grad > 12))

    def predict(self, im, compact):
        score, mask = self.score(im, compact)
        if score <= self.limit:
            return None
        result = np.zeros_like(mask, "uint8")
        hull = cv.convexHull(cv.findNonZero(np.uint8(mask)))
        cv.fillConvexPoly(result, hull, 1)
        return cv.dilate(result, np.ones((3, 3), "uint8")) > 0
