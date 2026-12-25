"""Learn color variation in the coordinate system of each recurring component."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .endpoint_surface import transform


def coordinates(box, side, size, points):
    """Use normal dimensions so damage cannot stretch the reference view."""
    shape = np.array(size[::-1])
    pose = np.asarray(box, dtype=float).copy()
    pose[2:4] = shape
    return transform(pose, side, (points - 5.5) / shape)


def crop(image, box, side, size):
    y, x = np.indices((size[0] + 12, size[1] + 12))
    grid = coordinates(box, side, size, np.stack([x, y], -1))
    return cv.remap(image, grid, None, cv.INTER_LINEAR)


def register(image, reference, initial):
    """Fit only rigid motion. A defect should not deform the normal template."""
    region = np.zeros_like(reference)
    region[8:-8, 8:-8] = 255
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    try:
        _, fit = cv.findTransformECC(
            reference,
            gray,
            initial.copy(),
            cv.MOTION_EUCLIDEAN,
            (3, 15, 0.0001),
            region,
            3,
        )
        if np.max(abs(fit[:, 2])) < 12:
            initial = fit
    except cv.error:
        # Correlation can be undefined for blank or disjoint views.
        pass
    return cv.warpAffine(
        image,
        initial,
        reference.shape[::-1],
        flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
    ), initial


def project(mask, matrix, box, side, shape):
    points = np.float32([[0, 0], [1, 0], [0, 1]])
    source = points @ matrix[:, :2].astype(float).T + matrix[:, 2]
    targets = coordinates(box, side, np.array(mask.shape) - 12, source)
    return (
        cv.warpAffine(
            np.uint8(mask),
            cv.getAffineTransform(points, targets),
            shape[::-1],
            flags=cv.INTER_NEAREST,
        )
        > 0
    )


@dataclass
class ColorReference:
    mean: np.ndarray
    precision: np.ndarray
    features: np.ndarray

    @classmethod
    def fit(cls, views):
        colors = views.astype("f")
        mean = colors.mean(0)
        diff = colors - mean
        cov = np.einsum("nxyc,nxyd->xycd", diff, diff) / len(colors)
        precision = np.linalg.inv(cov + np.eye(3) * 16).astype("f")
        spread = np.log1p(colors.std(0))
        features = np.concatenate(
            [
                mean / 128 - 1,
                spread,
                cv.blur(mean, (9, 9)) / 128 - 1,
                cv.blur(spread, (9, 9)),
            ],
            2,
        )
        return cls(mean, precision, features)

    def errors(self, views):
        diff = views.astype("f") - self.mean
        values = np.sqrt(np.einsum("nxyc,xycd,nxyd->nxy", diff, self.precision, diff))
        return np.stack([cv.blur(x, (5, 5)) for x in values])

    @torch.no_grad()
    def scale(self, net):
        return net(torch.from_numpy(self.features)).numpy()[:, :, 0].clip(1)


@dataclass
class ConstantScale:
    value: float

    def __call__(self, x):
        return x.new_full((*x.shape[:-1], 1), self.value)


def fit_scale(data, seed, *, steps=800):
    """Predict an upper quantile of normal error across appearance classes."""
    features = []
    errors = []
    repeats = []
    for ref, values in data:
        x = ref.features[8:-8, 8:-8].reshape(-1, 12)
        features.append(x)
        errors.append(values[:, 8:-8, 8:-8].reshape(len(values), -1).T.flatten())
        repeats.append(np.full(len(x), len(values)))
    x = torch.from_numpy(np.concatenate(features))
    y = torch.from_numpy(np.concatenate(errors))
    ids = torch.repeat_interleave(
        torch.arange(len(x)), torch.from_numpy(np.concatenate(repeats))
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            batch = torch.randint(len(y), (4096,))
            residual = y[batch] - net(x[ids[batch]])[:, 0]
            loss = (0.999 * residual.relu() + 0.001 * (-residual).relu()).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def regions(error, scale):
    excess = (error / scale - 1).clip(0)
    excess[:8] = excess[-8:] = 0
    excess[:, :8] = excess[:, -8:] = 0
    _, labels = cv.connectedComponents(np.uint8(excess > 0))
    mass = np.bincount(labels.ravel(), weights=excess.ravel() ** 2)
    return labels, mass


@dataclass
class RegisteredView:
    size: tuple
    references: list
    color: ColorReference
    scale: np.ndarray
    limit: float
    in_sample: float

    def align(self, image):
        matrix = np.eye(2, 3, dtype="f")
        result = image
        for ref in self.references:
            result, matrix = register(image, ref, matrix)
        return result, matrix

    @classmethod
    def prepare(cls, size, views, align=True):
        raw = np.stack(views)
        aligned = raw
        refs = []
        matrices = [np.eye(2, 3, dtype="f") for _ in raw]
        for _ in range(2 if align else 0):
            ref = cv.cvtColor(
                np.median(aligned, axis=0).astype("uint8"), cv.COLOR_BGR2GRAY
            )
            refs.append(ref)
            results = [
                register(im, ref, m) for im, m in zip(raw, matrices, strict=True)
            ]
            aligned = np.stack([a for a, _ in results])
            matrices = [m for _, m in results]
        return cls(size, refs, ColorReference.fit(aligned), None, 0.0, 0.0), aligned

    def calibrate(self, net, aligned, folds, held):
        self.scale = self.color.scale(net)
        checks = np.stack([self.align(im)[0] for im in held])

        def peak(ref, scale, images):
            return max(
                float(regions(err, scale)[1].max()) for err in ref.errors(images)
            )

        self.in_sample = max(
            peak(self.color, self.scale, aligned), peak(self.color, self.scale, checks)
        )
        self.limit = self.in_sample
        # Both endpoints of the same photograph stay in the same fold.
        for fold in (0, 1):
            ref = ColorReference.fit(aligned[folds != fold])
            self.limit = max(
                self.limit, peak(ref, ref.scale(net), aligned[folds == fold])
            )

    def evaluate(self, patch):
        image, matrix = self.align(patch)
        error = self.color.errors(image[None])[0]
        labels, mass = regions(error, self.scale)
        return labels, mass, matrix


@dataclass
class RegisteredColor:
    surface: object
    models: dict

    @classmethod
    def learn(cls, surface, train, validation, seed, *, align=True, constant=False):
        if surface is None:
            return None
        obj = cls(surface, {})

        def collect(images):
            groups = {}
            for j, image in enumerate(images):
                for size, patch, _, _ in obj.samples(image):
                    groups.setdefault(size, []).append((j % 2, patch))
            return groups

        groups = collect(train)
        held = collect(validation)
        data = []
        batches = []
        for size in sorted(groups):
            folds, views = zip(*groups[size])
            folds = np.array(folds)
            if (
                min(size) <= 16
                or size not in held
                or np.bincount(folds, minlength=2).min() < 8
            ):
                continue
            model, aligned = RegisteredView.prepare(size, views, align)
            obj.models[size] = model
            data.append((model.color, model.color.errors(aligned)))
            batches.append((model, aligned, folds, [v for _, v in held[size]]))
        if not data:
            return None
        if constant:
            # Control for learning a spatially varying error scale. Match the
            # quantile of the training objective using one shared statistic.
            values = np.concatenate([z[:, 8:-8, 8:-8].ravel() for _, z in data])
            net = ConstantScale(float(np.quantile(values, 0.999)))
        else:
            net = fit_scale(data, seed)
        for model, aligned, folds, checks in batches:
            model.calibrate(net, aligned, folds, checks)
        return obj

    def samples(self, image):
        boxes = self.surface.boxes(image)
        if len(boxes) != 2:
            return
        frame = np.rot90(image) if self.surface.vertical else image
        for side, box in enumerate(boxes):
            heights = self.surface.heights
            size = (
                round(heights[np.argmin(abs(heights - box[3]))]),
                round(self.surface.typical_width),
            )
            yield size, crop(frame, box, side, size), box, side

    def report(self):
        return [
            {"size": list(size), "in_sample": model.in_sample, "limit": model.limit}
            for size, model in self.models.items()
        ]

    def predict(self, image, *, cross_fit=True, pooled=True):
        # The conditional scale has the same training target for every size.
        # Pool the upper envelope to protect variants with fewer extreme views.
        thresholds = {
            size: model.limit if cross_fit else model.in_sample
            for size, model in self.models.items()
        }
        shape = image.shape[:2]
        mask = np.zeros(shape[::-1] if self.surface.vertical else shape, bool)
        for size, patch, box, side in self.samples(image):
            model = self.models.get(size)
            if model is None:
                continue
            labels, mass, matrix = model.evaluate(patch)
            selected = mass > (max(thresholds.values()) if pooled else thresholds[size])
            if selected.any():
                mask |= project(selected[labels], matrix, box, side, mask.shape)
        if not mask.any():
            return None
        return np.rot90(mask, -1) if self.surface.vertical else mask
