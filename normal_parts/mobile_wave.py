"""Learn faint repeating texture from artificial insertions into normal scenes."""

import cv2 as cv
import numpy as np
import torch

from .mobile_transplant import MobileTransplant
from .zone_context import ShapeNet


def evidence(im):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    grad = g - cv.GaussianBlur(g, (11, 11), 2)
    std = np.sqrt(cv.blur(grad**2, (13, 13)) + 3)
    return np.uint8(np.dstack([g, 128 + grad * 50 / std, 128 + grad * 6]).clip(0, 255))


Y, X = np.mgrid[:96, :96].astype("f")


def wave(_source, dest, rng):
    """Vary phase, contrast, scale, curvature and orientation independently."""
    x, y = rng.uniform(14, 82, 2)
    theta = rng.uniform(0, np.pi)
    u = (X - x) * np.cos(theta) + (Y - y) * np.sin(theta)
    v = (Y - y) * np.cos(theta) - (X - x) * np.sin(theta)
    h, w = rng.uniform(10, 45), rng.uniform(5, 19)
    a = ((u / h) ** 4 + (v / w) ** 4 < 1).astype("f")
    z = (
        u + v * rng.uniform(-0.35, 0.35) + v**2 * rng.uniform(-0.025, 0.025)
    ) * rng.uniform(0.65, 1.65)
    amp = rng.uniform(3, 27)
    wave = np.cos(z) * amp + np.cos(z * 2 + rng.random() * 5) * amp * 0.3
    light = rng.uniform(25, 105) + np.cos(v / w * 3) * rng.uniform(0, 32)
    copy = light + wave + rng.normal(0, 2, z.shape)
    alpha = cv.GaussianBlur(a, (7, 7), rng.uniform(0.6, 1.8))[..., None] * rng.uniform(
        0.55, 1.0
    )
    return np.uint8(dest * (1 - alpha) + copy[..., None].clip(0, 255) * alpha), a


def train(
    images,
    box,
    seed,
    steps=650,
    *,
    generate=wave,
    transform=evidence,
    shuffled_negatives=False,
):
    """Sample matching donor and recipient crops for wave and copy controls."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = ShapeNet().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    n = 96
    left, top, w, h = box
    for step in range(steps):
        if step == int(0.8 * steps):
            opt.param_groups[0]["lr"] = 0.0006
        batch = []
        for j, (i, y, x) in enumerate(
            rng.integers([len(images), h - n + 1, w - n + 1], size=(12, 3))
        ):
            y += top
            x += left
            dest = images[i, y : y + n, x : x + n]
            if j % 3:
                source = images[rng.integers(len(images)), y : y + n, x : x + n]
                dest, target = generate(source, dest, rng)
            else:
                target = np.zeros((n, n), "f")
                if shuffled_negatives and j % 6 == 0:
                    dest, footprint = wave(None, dest, rng)
                    inside = footprint > 0
                    dest[inside] = rng.permutation(dest[inside])
            batch.append((transform(dest), target))
        x, y = map(np.stack, zip(*batch))
        pred = net(torch.from_numpy(x))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            pred,
            torch.nn.functional.avg_pool2d(torch.from_numpy(y), 2),
            pos_weight=torch.tensor(3.0),
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


class MobileWave(MobileTransplant):
    @classmethod
    def learn(cls, images, validation, box, radius, seed, *, shuffled_negatives=False):
        x, y, w, h = box
        margin = round(2.5 * radius)
        if min(w, h) < 96 or min(w, h) <= 2 * margin:
            return None
        self = cls()
        self.region = np.s_[
            (y + margin + 1) // 2 : (y + h - margin + 1) // 2,
            (x + margin + 1) // 2 : (x + w - margin + 1) // 2,
        ]
        self.net = train(images, box, seed, shuffled_negatives=shuffled_negatives)
        self.limit = max(self.response(im)[0] for im in validation)
        self.brightness = float(
            np.median(
                np.stack(
                    [
                        cv.cvtColor(im, cv.COLOR_BGR2GRAY)[
                            y + margin : y + h - margin, x + margin : x + w - margin
                        ]
                        for im in validation
                    ]
                )
            )
        )
        return self

    free_limit = None

    def isolated(self, image, mask):
        """Check separation from both families of detected components."""
        points = self.mobile.landmarks.locate(image)[0][:-1, :2]
        compact = self.mobile.locate(image)[:-1, :2]
        ys, xs = np.nonzero(mask)
        for x, y in np.vstack((points, compact)):
            if np.any((xs - x) ** 2 + (ys - y) ** 2 <= self.mobile.radius**2):
                return False
        return True

    def candidate(self, image, limit):
        score, (x, y), logits = self.response(image)
        if score <= limit:
            return score, None
        mask = self.segment(image, x, y, logits)
        if mask is not None:
            gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
            if np.median(gray[mask]) >= self.brightness:
                mask = None
        return score, mask

    def calibrate_free(self, mobile, train, validation):
        """Calibrate isolated dim proposals on matching normal observations."""
        self.mobile = mobile
        high = 0.0
        for split in (train, validation):
            for image in split:
                score, mask = self.candidate(image, high)
                if mask is not None and self.isolated(image, mask):
                    high = score
        self.free_limit = high if high > 0 else None

    def predict(self, image):
        cutoff = (
            self.limit if self.free_limit is None else min(self.limit, self.free_limit)
        )
        score, mask = self.candidate(image, cutoff)
        if mask is None or score > self.limit:
            return mask
        return mask if self.isolated(image, mask) else None

    @torch.no_grad()
    def response(self, image):
        # The segmentation head operates at half resolution.
        logits = self.net(torch.from_numpy(evidence(image)[None]))[0].numpy()
        score = cv.blur(np.maximum(logits, 0), (9, 9))
        interior = np.zeros_like(score)
        interior[self.region] = score[self.region]
        y, x = np.unravel_index(interior.argmax(), score.shape)
        return float(interior[y, x]), (2 * x, 2 * y), logits
