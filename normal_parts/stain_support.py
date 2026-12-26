"""Learn stain boundaries from chromatic rarity and image-level count changes."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .color_abundance import codes, spectrum
from .data import load_normals
from .discontinuity import SurfaceNet
from .fine_surface_check import evaluate_detector
from .textured_insert import Insert


def stain(crop, rng):
    mask = np.zeros(crop.shape[:2], "f")
    center = tuple(rng.integers(16, 48, 2).tolist())
    axes = tuple(rng.integers(4, 30, 2).tolist())
    cv.ellipse(mask, center, axes, rng.uniform(0, 180), 0, 360, 1, -1)
    alpha = cv.GaussianBlur(mask, (7, 7), rng.uniform(0.35, 1.8))
    # Preserve some of the original texture under a translucent discoloration.
    paint = rng.uniform(0, 255, 3)
    if rng.random() < 0.5:
        paint = rng.uniform(30, 245) + rng.normal(0, 15, 3)
    opacity = rng.uniform(0.25, 1.0) * alpha[..., None]
    return np.uint8(np.clip(crop + (paint - crop) * opacity, 0, 255)), alpha


def encode(image, index, current, high):
    extra = np.maximum(current - high, 0) / (1 + high)
    return np.dstack(
        (
            image,
            np.uint8(255 / (1 + high[index])),
            np.uint8(255 * extra[index] / (1 + extra[index])),
        )
    )


def fit(train, seed, steps=650):
    rng = np.random.default_rng(seed)
    spectra = np.stack([spectrum(codes(im)) for im in train])
    # Each crop is compared against maxima from the opposite half of training.
    maxima = np.stack([spectra[i::2].max(0) for i in (0, 1)])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = SurfaceNet(5).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        for step in range(steps):
            if step == steps * 4 // 5:
                opt.param_groups[0]["lr"] = 0.0006
            batch = []
            for j, (k, y, x) in enumerate(
                rng.integers(np.array(train.shape[:3]) - [0, 63, 63], size=(12, 3))
            ):
                crop = train[k, y : y + 64, x : x + 64]
                current = spectra[k]
                if j % 3:
                    altered, target = stain(crop, rng)
                    idx = codes(altered)
                    current = np.sqrt(
                        (
                            current**2 - spectrum(codes(crop)) ** 2 + spectrum(idx) ** 2
                        ).clip(0)
                    )
                else:
                    altered, target, idx = crop, np.zeros((64, 64), "f"), codes(crop)
                batch.append((encode(altered, idx, current, maxima[1 - k % 2]), target))
            inputs, truth = map(np.stack, zip(*batch))
            pred = net(torch.from_numpy(inputs))
            loss = F.binary_cross_entropy_with_logits(
                pred,
                F.avg_pool2d(torch.from_numpy(truth), 2),
                pos_weight=torch.tensor(3.0),
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval(), maxima.max(0)


class Stain(Insert):
    @classmethod
    def learn(cls, train, val, seed):
        net, high = fit(train, seed)
        model = cls(net, {})
        model.high = high
        peaks = [cls.peaks(net.raw(model.inputs(im))) for im in val]
        model.limits["high"] = np.max(peaks, 0).tolist()
        return model

    def inputs(self, image):
        index = codes(image)
        return encode(image, index, spectrum(index), self.high)

    def masks(self, image):
        return super().masks(self.inputs(image))


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    root = Path(sys.argv[2])
    train, val = (
        load_normals(root / group / "good") for group in ("train", "validation")
    )
    model = Stain.learn(train, val, seed)
    record = evaluate_detector(root, model)
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "xt") as stream:
        json.dump(record, stream, allow_nan=False)
