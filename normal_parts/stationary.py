"""Learn stationary structure from ordinary views and localize erased material."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .discontinuity import SurfaceNet


def gray(image):
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY)


def fit(ims, seed, steps=400):
    ref = np.uint8(np.median(ims, 0))
    mode = np.median(ref)
    d = np.uint8(np.abs(ref.astype("f") - mode))
    _, b = cv.threshold(d, 0, 1, cv.THRESH_OTSU)
    pts = np.column_stack(np.where(b))
    if not len(pts) or min(ref.shape) < 64:
        return None
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = SurfaceNet(2).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    n = 64
    for step in range(steps):
        if step == int(0.8 * steps):
            opt.param_groups[0]["lr"] = 0.0006
        batch = []
        for j in range(18):
            y, x = (pts[rng.integers(len(pts))] - rng.integers(16, 48, 2)).clip(
                0, np.array(ref.shape) - n
            )
            z = np.s_[y : y + n, x : x + n]
            im = ims[rng.integers(len(ims))][z].copy()
            target = np.zeros((n, n), "f")
            if j % 3:
                h, w = rng.integers(15, 76, 2)
                v, u = rng.integers(16, 48, 2)
                cv.rectangle(
                    target, (u - w // 2, v - h // 2), (u + w // 2, v + h // 2), 1, -1
                )
                alpha = cv.GaussianBlur(target, (5, 5), 0.8)
                im = np.uint8(
                    (im * (1 - alpha) + alpha * (mode + rng.uniform(-7, 7))).clip(
                        0, 255
                    )
                )
                target *= b[z]
            batch.append((np.stack([im, ref[z]], 2), target))
        a, l = map(np.stack, zip(*batch))
        pred = net(torch.from_numpy(a))
        loss = F.binary_cross_entropy_with_logits(
            pred, F.avg_pool2d(torch.from_numpy(l), 2), pos_weight=torch.tensor(1.5)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), ref, pts


def register(g, ref):
    """Align the reference to this view while limiting the influence of moving objects."""
    mask = np.uint8(np.abs(ref.astype("f") - np.median(ref)) > 40)
    weights = cv.dilate(mask, np.ones((13, 13), "uint8"))
    try:
        _, warp = cv.findTransformECC(
            ref,
            g,
            np.eye(2, 3, dtype="f"),
            cv.MOTION_EUCLIDEAN,
            (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 15, 0.0005),
            weights,
            5,
        )
    except cv.error:
        return ref
    return cv.warpAffine(ref, warp, ref.shape[1::-1], borderMode=cv.BORDER_REFLECT)


class Stationary:
    @torch.no_grad()
    def response(self, g, ref):
        inputs = np.stack([g, ref], 2)[None]
        s = self.net(torch.from_numpy(inputs))[0].numpy()
        energy = cv.blur(s.clip(0, 8), (13, 13))
        return float(energy.max()), cv.resize(s, g.shape[::-1]) > 0

    @classmethod
    def learn(cls, train, validation, seed):
        fitted = fit(np.stack([gray(im) for im in train[::3]]), seed)
        if fitted is None:
            return None
        self = cls()
        self.net, self.ref, pts = fitted
        rng = np.random.default_rng(seed)
        clean = []
        synthetic = []
        for im in validation:
            g = gray(im)
            ref = register(g, self.ref)
            clean.append(self.response(g, ref)[0])
            y, x = pts[rng.integers(len(pts))]
            edited = g.copy()
            cv.rectangle(
                edited, (x - 24, y - 24), (x + 24, y + 24), float(np.median(ref)), -1
            )
            synthetic.append(self.response(edited, ref)[0])
        self.normal = max(clean)
        self.edited = float(np.percentile(synthetic, 10))
        if self.edited <= self.normal:
            return None
        self.limit = (self.normal + self.edited) / 2
        return self

    def predict(self, image):
        g = gray(image)
        score, mask = self.response(g, register(g, self.ref))
        return mask if score > self.limit else None
