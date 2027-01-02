"""Compare spatial color and learned feature residuals with matched calibration."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .data import read
from .shared_dense_scale import channels, frame, main, test_examples
from .shared_dense_transfer import metrics


@torch.no_grad()
def codes(net, image):
    image = frame(image, 320)
    rgb = image[::2, ::2].astype("f") / 127.5 - 1
    early = net[:4](channels(image)[None])[0].permute(1, 2, 0).numpy()
    return rgb, early


@dataclass
class Reference:
    mean: np.ndarray
    scale: np.ndarray
    precision: np.ndarray

    @classmethod
    def learn(cls, values):
        # Batch by position to bound temporary storage when estimating covariances.
        mean = values.mean(0)
        dim = mean.shape[-1]
        centered = values - mean
        var = np.mean(centered**2, axis=0)
        scale = np.sqrt(var + 0.1 * var.mean((0, 1)) + 1e-6)
        floor = np.diag(0.1 * var.mean((0, 1)) + 1e-6)
        precision = np.empty((*mean.shape, dim), "f")
        for start in range(0, len(mean), 8):
            sel = slice(start, start + 8)
            x = centered[:, sel].transpose(1, 2, 3, 0).copy()
            covariance = (x @ x.swapaxes(-1, -2)) / len(values)
            precision[sel] = np.linalg.inv(covariance + floor)
        return cls(mean, scale, precision)

    def maps(self, values):
        delta = values - self.mean
        independent = np.sqrt(np.mean((delta / self.scale) ** 2, axis=-1))
        joint = np.einsum("...i,...ij,...j->...", delta, self.precision, delta)
        return cv.blur(independent, (3, 3)), cv.blur(
            np.sqrt(np.maximum(joint, 0) / delta.shape[-1]), (3, 3)
        )


def calibrate(net, images):
    samples = [codes(net, image) for image in images]
    return [Reference.learn(np.stack(group)) for group in zip(*samples, strict=True)]


def fields(net, ref, image):
    out = {}
    for name, model, value in zip(
        ("color", "neural"), ref, codes(net, image), strict=True
    ):
        out[name], out[name + "_joint"] = model.maps(value)
    return out


def evaluate(root, net, seed, train):
    ref = calibrate(net, train)
    limits = {}
    for path in sorted(root.glob("validation/good/*.png")):
        for name, field in fields(net, ref, read(path)).items():
            limits[name] = max(limits.get(name, 0.0), float(field.max()))
    test, truth = test_examples(root)
    rows = {name: [] for name in limits}
    for image in test:
        for name, field in fields(net, ref, image).items():
            rows[name].append(field - limits[name] / 2)
    for name, values in rows.items():
        yield f"{root.name} {seed} {name} {metrics(values, truth, limits[name] / 2)}"


if __name__ == "__main__":
    main(evaluate)
