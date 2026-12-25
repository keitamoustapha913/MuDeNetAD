"""Learn a frame by distinguishing observed patch positions from shuffled ones."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def descriptor(image):
    h, w = image.shape[:2]
    a = (
        cv.resize(image, (w // 4, h // 4), interpolation=cv.INTER_AREA).astype("f")
        / 255
    )
    return np.dstack(
        [a, a - cv.blur(a, (5, 5)), cv.Sobel(a, -1, 1, 0), cv.Sobel(a, -1, 0, 1)]
    )


def peak(response, *, bounded=True):
    """Signed displacement of the best match on the quarter-resolution grid."""
    h, w = response.shape
    x, y = w // 2, h // 2
    if not bounded:
        # Match the prior filter's tie order, including a flat image.
        v, u = np.unravel_index(response.argmax(), response.shape)
        return np.array([(u + x) % w - x, (v + y) % h - y]) * 4
    m, n = w // 6, h // 6
    field = np.fft.fftshift(response)
    _, _, _, (u, v) = cv.minMaxLoc(field[y - n : y + n + 1, x - m : x + m + 1])
    return np.array([u - m, v - n]) * 4


@dataclass
class PositionFrame:
    shape: tuple
    net: nn.Module
    mean: torch.Tensor
    scale: torch.Tensor
    kernel: torch.Tensor

    @classmethod
    def learn(cls, images, seed, *, steps=400):
        if not len(images) or min(images[0].shape[:2]) < 16 or steps < 1:
            raise ValueError("Expected normal photographs and training steps")
        data = torch.from_numpy(np.stack([descriptor(im) for im in images]))
        n, h, w, c = data.shape
        mean = data.mean((0, 1, 2))
        scale = data.std((0, 1, 2)).clamp_min(0.01)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(c, 32), nn.SiLU(), nn.Linear(32, 12), nn.Tanh()
            )
            locations = nn.Parameter(torch.zeros(h * w, 12))
            opt = torch.optim.AdamW([*net.parameters(), locations], lr=0.025)
            flat = data.reshape(n, -1, c)
            for _ in range(steps):
                ids = torch.randint(h * w, (4096,))
                values = flat[torch.randint(n, ids.shape), ids]
                encoded = net((values - mean) / scale)
                other = torch.randint(h * w, ids.shape)
                positive = (locations[ids] * encoded).sum(1)
                negative = (locations[other] * encoded).sum(1)
                loss = F.softplus(-positive).mean() + F.softplus(negative).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        # Correlation sums the learned local logits for each common translation.
        template = locations.detach().reshape(h, w, 12).permute(2, 0, 1)
        return cls(
            images[0].shape[:2],
            net.eval(),
            mean,
            scale,
            torch.fft.rfft2(template).conj(),
        )

    @torch.no_grad()
    def response(self, image):
        if image.shape[:2] != self.shape:
            raise ValueError("Expected the training frame size")
        features = torch.from_numpy(descriptor(image))
        encoded = self.net((features - self.mean) / self.scale).permute(2, 0, 1)
        field = (torch.fft.rfft2(encoded) * self.kernel).sum(0)
        return torch.fft.irfft2(field, s=features.shape[:2]).numpy()

    def estimate(self, image):
        return peak(self.response(image))


def alternatives(image, ridge, learned):
    a = ridge.response(image)
    b = learned.response(image)
    return {
        "prior": peak(a, bounded=False),
        "bounded": peak(a),
        "neural": peak(b),
        "free": peak(b, bounded=False),
    }


@dataclass
class FramePolicy:
    """Choose one registration method using independent clean photographs."""

    ridge: object
    learned: PositionFrame
    errors: dict

    @property
    def selected(self):
        return min(("prior", "bounded", "neural"), key=self.errors.get)

    @classmethod
    def fit(cls, train, validation, seed, *, ridge=None):
        from .frame_offset import FrameOffset

        if not len(validation):
            raise ValueError("Frame selection needs normal validation images")
        if ridge is None:
            ridge = FrameOffset.learn(train)
        learned = PositionFrame.learn(train, seed)
        rng = np.random.default_rng(seed + 134)
        errors = {}
        for image in validation:
            draw = np.rint(rng.uniform(-0.13, 0.13, 2) * image.shape[1::-1]).astype(int)
            moved = cv.warpAffine(
                image,
                np.float32([[1, 0, draw[0]], [0, 1, draw[1]]]),
                image.shape[1::-1],
                borderMode=cv.BORDER_REPLICATE,
            )
            for im, delta in ((image, np.zeros(2, dtype=int)), (moved, draw)):
                for name, offset in alternatives(im, ridge, learned).items():
                    errors.setdefault(name, []).append(
                        float(np.sum((offset - delta) ** 2))
                    )
        return cls(
            ridge, learned, {k: float(np.mean(v) ** 0.5) for k, v in errors.items()}
        )

    def estimate(self, image):
        if self.selected == "neural":
            return self.learned.estimate(image)
        if self.selected == "bounded":
            return peak(self.ridge.response(image))
        return self.ridge.estimate(image)
