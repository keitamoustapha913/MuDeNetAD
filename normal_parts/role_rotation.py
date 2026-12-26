"""Recognize unexpected orientation from rotated examples of each learned region."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .conflict_pixels import ordered
from .discovery import appearance_modes
from .landmark_targets import correspondence
from .role_exchange import extent

BINS = 16


def crop(image, point, side):
    return cv.getRectSubPix(
        cv.cvtColor(image, cv.COLOR_BGR2GRAY), (side, side), tuple(np.float32(point))
    )


def normalized(patch):
    small = cv.resize(patch, (40, 40), interpolation=cv.INTER_AREA).astype("f")
    return (small - cv.blur(small, (7, 7))) / (small.std() + 1)


def rotate(image, angle):
    center = (len(image) - 1) / 2
    return cv.warpAffine(
        image,
        cv.getRotationMatrix2D((center, center), angle, 1),
        image.shape[::-1],
        borderMode=cv.BORDER_REFLECT,
    )


def aperture(size):
    y, x = np.indices((size, size), dtype="f") - (size - 1) / 2
    return np.clip(size * 0.45 - np.hypot(x, y), 0, 1)


def fit(patches, seed, *, masked=False):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(1, 12, 5, 2, 2),
        nn.SiLU(),
        nn.Conv2d(12, 24, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(24, 32, 3, 2, 1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(800, BINS),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    x = torch.from_numpy(patches[:, None])
    window = torch.from_numpy(aperture(x.shape[-1])) if masked else 1.0
    for step in range(500):
        idx = torch.randint(len(x), (32,))
        labels = torch.randint(BINS, (32,))
        angles = (labels + torch.rand(32) * 0.4 - 0.2) * (2 * np.pi / BINS)
        c, s = angles.cos(), angles.sin()
        shift = torch.randn(2, 32) * 0.04
        theta = torch.stack((c, -s, shift[0], s, c, shift[1]), 1).reshape(-1, 2, 3)
        grid = F.affine_grid(theta, x[idx].shape, align_corners=False)
        batch = F.grid_sample(
            x[idx], grid, padding_mode="reflection", align_corners=False
        )
        loss = F.cross_entropy(net(batch * window), labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@dataclass
class Rotation:
    detector: object
    centers: np.ndarray
    side: int
    bounds: list
    nets: list
    templates: list
    limits: list
    masked: bool = False
    search: bool = False

    @classmethod
    def learn(cls, detector, train, val, seed, *, masked=False, search=False):
        labels = appearance_modes(train, seed)
        points = correspondence(np.stack([detector.locate(im)[0][:-1] for im in train]))
        radius = round(detector.radius * max(train.shape[1:3]) / 96)
        side = 3 * radius
        model = cls(detector, points.mean(0), side, [], [], [], [], masked, search)
        for j, ps in enumerate(points.transpose(1, 0, 2)):
            regions = np.stack(
                [crop(im, pt, side) for im, pt in zip(train, ps, strict=True)]
            )
            bound = extent(regions, labels)
            if bound is None:
                return None
            model.bounds.append(bound)
            features = np.stack([normalized(im) for im in regions])
            with torch.random.fork_rng(devices=[]):
                model.nets.append(fit(features, seed + j, masked=masked))
            model.templates.append(
                np.stack([features[labels == k].mean(0) for k in np.unique(labels)])
            )
        calibration = np.array([model.measure(im)[1] for im in val])
        model.limits = np.stack(
            (
                calibration[:, :, 0].max(0),
                calibration[:, :, 1].min(0),
                calibration[:, :, 2].max(0),
            ),
            1,
        )
        return model

    @torch.no_grad()
    def measure(self, image):
        points = ordered(self.centers, self.detector.locate(image)[0][:-1])
        values = []
        for pt, net, templates in zip(points, self.nets, self.templates, strict=True):
            x = normalized(crop(image, pt, self.side))
            network_input = x * aperture(len(x)) if self.masked else x
            prob = (
                net(torch.from_numpy(network_input[None, None])).softmax(1)[0].numpy()
            )
            j = int(prob.argmax())

            def match(angle, x=x, templates=templates):
                view = rotate(x, -angle)
                return max(
                    float(
                        cv.matchTemplate(view, t[5:-5, 5:-5], cv.TM_CCOEFF_NORMED).max()
                    )
                    for t in templates
                )

            before = match(0)
            if self.search:
                scores = [match(k * 360 / BINS) for k in range(BINS)]
                j = int(np.argmax(scores))
                after = scores[j]
            else:
                after = match(j * 360 / BINS)
            values.append(
                [1 - float(prob[0]), after, after - before, j, float(prob[j]), before]
            )
        return points, values

    def proposals(self, image):
        points, values = self.measure(image)
        outputs = {}
        for i, (pt, row, bound) in enumerate(
            zip(points, values, self.bounds, strict=True)
        ):
            j = row[3]
            if not j:
                continue
            lo, hi = np.asarray(bound)
            base = np.zeros(image.shape[:2], np.uint8)
            cv.rectangle(
                base,
                tuple(np.rint(pt + lo).astype(int)),
                tuple(np.rint(pt + hi).astype(int)),
                1,
                -1,
            )
            warp = cv.getRotationMatrix2D(tuple(np.float32(pt)), j * 360 / BINS, 1)
            turned = cv.warpAffine(
                base, warp, image.shape[1::-1], flags=cv.INTER_NEAREST
            )
            outputs[i] = (row, base.astype(bool), (base | turned).astype(bool))
        return outputs


def select(proposals, limits, mode):
    """Choose one role with the strongest correction to template agreement."""
    supported = []
    for j, (row, *_) in proposals.items():
        unusual, quality, gain, _angle, confidence, before = row
        high, low, normal_gain = limits[int(j)]
        rules = {
            "neural": unusual > high,
            "improved": unusual > high and gain > normal_gain,
            "restored": unusual > high and gain > normal_gain and quality >= low,
            "recovered": unusual > high
            and gain > normal_gain
            and quality >= low > before,
        }
        if rules[mode]:
            supported.append((gain, confidence, j))
    return max(supported)[2] if supported else None


def correct(model, image, prior, *, mode="restored", union=True):
    """Replace a warning only when the proposed rotation passes the selected check."""
    if model is None:
        return prior
    proposals = model.proposals(image)
    j = select(proposals, model.limits, mode)
    if j is None:
        return prior
    return proposals[j][2 if union else 1]


@dataclass
class RotationFallback:
    """Check orientation only where learned variants and landmarks are available."""

    prior: object
    rotation: Rotation | None

    @classmethod
    def learn(cls, train, val, seed, *, joint=None):
        from .variant_residual import RegisteredFallback

        prior = RegisteredFallback.learn(train, val, seed, joint=joint)
        detector = prior.prior.prior.joint.composition.detector
        rotation = None
        if prior.residual is not None and detector is not None:
            rotation = Rotation.learn(
                detector, train, val, seed, masked=True, search=True
            )
        return cls(prior, rotation)

    def predict(self, image):
        prior = self.prior.predict(image)
        return (
            prior
            if prior.any()
            else correct(self.rotation, image, prior, mode="improved")
        )
