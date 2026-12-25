"""Learn low-contrast insertions by transplanting visible material from normal scenes."""

import cv2 as cv
import numpy as np
import torch

from .discontinuity import SurfaceNet
from .mobile_texture import features


def edit(source, dest, rng):
    # Crop bright foreground and vary its contrast independently of the scene.
    gray = cv.cvtColor(source, cv.COLOR_BGR2GRAY)
    mask = cv.morphologyEx(
        np.uint8(gray > 105), cv.MORPH_CLOSE, np.ones((7, 7), "uint8")
    )
    y, x = np.nonzero(mask)
    if not len(x):
        return dest, np.zeros(gray.shape, "f")
    i = rng.integers(len(x))
    shape = np.zeros_like(mask)
    cv.ellipse(
        shape,
        (int(x[i]), int(y[i])),
        tuple(map(int, rng.integers(10, 40, 2))),
        rng.uniform(0, 180),
        0,
        360,
        1,
        -1,
    )
    target = mask * shape
    a = cv.GaussianBlur(target.astype("f"), (5, 5), rng.uniform(0.4, 1.3))[..., None]
    dim = source * rng.uniform(0.09, 0.65) + rng.uniform(0, 27)
    return np.uint8(dest * (1 - a) + dim * a), target.astype("f")


def train(images, seed, steps=550):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = SurfaceNet(2).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    n = 72
    for step in range(steps):
        if step == int(0.8 * steps):
            opt.param_groups[0]["lr"] = 0.0006
        batch = []
        for j, (i, y, x) in enumerate(
            rng.integers(
                [len(images), images.shape[1] - n + 1, images.shape[2] - n + 1],
                size=(18, 3),
            )
        ):
            dest = images[i, y : y + n, x : x + n]
            if j % 3:
                source = images[rng.integers(len(images)), y : y + n, x : x + n]
                dest, target = edit(source, dest, rng)
            else:
                target = np.zeros((n, n), "f")
            batch.append((features(dest)[0], target))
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


class MobileTransplant:
    @classmethod
    def learn(cls, images, validation, box, radius, seed):
        self = cls()
        x, y, w, h = box
        margin = round(2.5 * radius)
        if min(images.shape[1:3]) < 72 or min(w, h) <= 2 * margin:
            return None
        self.region = np.s_[
            (y + margin + 1) // 2 : (y + h - margin + 1) // 2,
            (x + margin + 1) // 2 : (x + w - margin + 1) // 2,
        ]
        self.net = train(images, seed)
        self.limit = max(self.response(im)[0] for im in validation)
        return self

    def response(self, image):
        inputs, _ = features(image)
        logits = self.net.raw(inputs)
        # Exclude ordinary bright parts and the high-contrast perimeter.
        dim = cv.dilate(inputs[:, :, 0], np.ones((13, 13), "uint8"))[::2, ::2] < 165
        score = cv.blur(np.maximum(logits, 0) * dim, (9, 9))
        interior = np.zeros_like(score)
        interior[self.region] = score[self.region]
        y, x = np.unravel_index(interior.argmax(), score.shape)
        return float(interior[y, x]), (2 * x, 2 * y), logits

    def predict(self, image):
        score, (x, y), logits = self.response(image)
        if score <= self.limit:
            return None
        return self.segment(image, x, y, logits)

    @staticmethod
    def segment(image, x, y, logits):
        # The average can peak between two components. Use the strongest
        # pixel in its pooling window as the seed for connected growth.
        values = cv.resize(logits, image.shape[1::-1])
        area = np.s_[max(0, y - 8) : y + 9, max(0, x - 8) : x + 9]
        _, labels = cv.connectedComponents(np.uint8(values > -1))
        idx = labels[area].flat[values[area].argmax()]
        return labels == idx if idx else None
