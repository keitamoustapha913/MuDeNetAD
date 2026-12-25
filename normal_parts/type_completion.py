"""Predict a concealed component type directly from the other image patches."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def patches(image, centers, radius):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    side = 2 * round(1.45 * radius) + 1
    return np.stack(
        [
            cv.resize(
                cv.getRectSubPix(gray, (side, side), (float(x), float(y))),
                (32, 32),
                interpolation=cv.INTER_AREA,
            )
            for x, y in centers[:, :2]
        ]
    )


class TypeCompletion(nn.Module):
    def __init__(self, kinds):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv2d(1, 8, 5, stride=2),
            nn.SiLU(),
            nn.Conv2d(8, 12, 3, stride=2),
            nn.SiLU(),
            nn.Conv2d(12, 16, 3, stride=2),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, kinds),
        )
        self.decode = nn.Sequential(
            nn.Linear(kinds, 16), nn.SiLU(), nn.Linear(16, kinds)
        )

    def forward(self, images):
        n, k, h, w = images.shape
        own = self.encode((images.reshape(-1, 1, h, w).float() - 100) / 64).reshape(
            n, k, -1
        )
        # Exclude each target before pooling, even for an ambiguous prediction.
        weights = 1 - torch.eye(k, device=own.device)
        return own, self.decode(weights @ own.softmax(-1))

    @classmethod
    def fit(cls, images, labels, seed):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = cls(int(labels.max()) + 1)
            opt = torch.optim.AdamW(net.parameters(), lr=0.005)
            x = torch.tensor(images)
            y = torch.tensor(labels, dtype=torch.long)
            for _ in range(350):
                idx = torch.randint(len(x), (24,))
                batch = x[idx].float()
                if torch.rand(()) < 0.5:
                    batch = batch.flip(-1)
                if torch.rand(()) < 0.5:
                    batch = batch.flip(-2)
                batch = torch.rot90(batch, int(torch.randint(4, ())), (-1, -2))
                batch += torch.randn(*batch.shape[:2], 1, 1) * 6
                own, other = net(batch)
                loss = sum(
                    nn.functional.cross_entropy(z.flatten(0, 1), y[idx].flatten())
                    for z in (own, other)
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        return net.eval()

    @torch.no_grad()
    def measure(self, images):
        own, other = self(torch.tensor(images))
        return own.softmax(-1).numpy(), other.softmax(-1).numpy()

    def conflict(self, image, parts, radius):
        """Mean probability that the visible and predicted types disagree."""
        own, other = self.measure(patches(image, parts, radius)[None])
        return float((1 - (own * other).sum(-1)).mean())

    @classmethod
    def learn(cls, mobile, train, validation, seed):
        from .mobile_parts import radial

        def collect(images):
            centers = [mobile.locate(im)[:-1] for im in images]
            views = np.stack(
                [
                    patches(im, p, mobile.radius)
                    for im, p in zip(images, centers, strict=True)
                ]
            )
            features = np.stack(
                [
                    radial(im, p, mobile.radius)
                    for im, p in zip(images, centers, strict=True)
                ]
            )
            return centers, views, mobile.types.identify(features)[0]

        _, views, labels = collect(train)
        net = cls.fit(views, labels, seed)
        points, check, targets = collect(validation)
        if not net.validate_context(check, targets, seed):
            return None
        net.limit = max(
            net.conflict(im, p, mobile.radius)
            for im, p in zip(validation, points, strict=True)
        )
        return net

    def validate_context(self, check, targets, seed):
        """Require direct and masked predictions to beat both controls."""
        own, other = self.measure(check)
        self.accuracy = float(np.mean(other.argmax(-1) == targets))
        self.direct = float(np.mean(own.argmax(-1) == targets))
        self.baseline = float(np.bincount(targets.ravel()).max() / targets.size)
        # Shuffle whole contexts across independent photographs, preserving the
        # type frequencies and ordering of peaks within each photograph.
        rng = np.random.default_rng(seed)
        self.shuffled = float(
            np.mean(
                [
                    np.mean(other.argmax(-1)[rng.permutation(len(check))] == targets)
                    for _ in range(100)
                ]
            )
        )
        return min(self.direct, self.accuracy) > max(self.baseline, self.shuffled)
