"""Learn an outline from synthetic changes to spatially conditioned color palettes."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch import nn

from .site_color_density import indices


@dataclass
class Palette:
    offsets: np.ndarray
    distance: np.ndarray
    limits: np.ndarray

    @classmethod
    def learn(cls, train, validation, side=64):
        h, w = train[0].shape[:2]
        grid = (
            np.arange(h)[:, None] // side * ((w + side - 1) // side)
            + np.arange(w)[None, :] // side
        )
        offsets = (grid * 32768).astype("i")
        occupied = np.zeros((grid.max() + 1, 32768), bool)
        for im in train:
            occupied.ravel()[offsets + indices(im)] = True
        distances = np.array(
            [distance_transform_edt(~row.reshape(32, 32, 32)) for row in occupied],
            dtype="f",
        )
        model = cls(offsets, distances.ravel(), np.zeros(2))
        model.limits = limits(np.stack([peaks(model.field(im)) for im in validation]))
        return model

    def field(self, im):
        return self.distance[self.offsets + indices(im)]


def peaks(field):
    return np.array([cv.blur(field, (k, k)).max() for k in (15, 35)])


def limits(validation):
    return np.maximum(validation.max(0) * [2, 1.5], [0.8, 0.3])


def features(field):
    layers = [field, *[cv.blur(field, (k, k)) for k in (3, 7, 15, 35)]]
    x = np.stack(layers, axis=-1)
    return np.concatenate([np.log1p(x), x / np.maximum(x.max((0, 1)), 0.01)], axis=-1)


def examples(model, train, seed, count=320):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:96, :96]
    rows = []
    for j in range(count):
        im = train[rng.integers(len(train))]
        i, k = rng.integers([0, 0], np.array(im.shape[:2]) - 95)
        crop = im[i : i + 96, k : k + 96]
        ry, rx = rng.uniform(4, 36, 2)
        cy, cx = rng.uniform(30, 66, 2)
        target = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1
        alpha = cv.GaussianBlur(target.astype("f"), (0, 0), rng.uniform(0.4, 4))
        change = rng.normal(size=3) * rng.uniform(8, 55)
        altered = np.clip(crop + alpha[:, :, None] * change, 0, 255).astype("B")
        field = model.distance[model.offsets[i : i + 96, k : k + 96] + indices(altered)]
        if not (peaks(field) > model.limits).any():
            continue
        take = rng.choice(target.size, 256, replace=False)
        rows.append(
            np.column_stack(
                [features(field).reshape(-1, 10)[take], target.ravel()[take]]
            )
        )
    return np.vstack(rows) if rows else np.empty((0, 11), "f")


def fit(rows, seed, *, steps=400, shuffle=False):
    data = torch.from_numpy(rows)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(10, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(steps):
            batch = data[torch.randint(len(data), (1024,))]
            target = batch[:, -1:]
            if shuffle:
                target = target.roll(1, 0)
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(batch[:, :-1]), target
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval()


def connected(mask, peak):
    _, labels = cv.connectedComponents(mask.astype("B"))
    return labels == labels[peak] if mask[peak] else np.zeros_like(mask)


@torch.no_grad()
def outlines(field, nets):
    smooth = cv.blur(field, (9, 9))
    peak = np.unravel_index(smooth.argmax(), field.shape)
    result = {"direct": connected(smooth > 0.2 * smooth.max(), peak)}
    x = features(field)
    use = x[:, :, -1] > 0
    data = torch.from_numpy(x[use])
    for name, net in nets.items():
        score = np.zeros_like(field)
        score[use] = net(data).squeeze(1).sigmoid().numpy()
        result[name] = connected(score > 0.5, peak)
        if name == "away":
            result["wide"] = connected(score > 0.1, peak)
            result["soft"] = connected(score > 0.25, peak)
    return result


METHODS = (
    "pair_transfer",
    "global_direct",
    "direct",
    "shuffled",
    "home",
    "away",
    "shared",
    "soft",
    "wide",
)


def networks(samples, root, seed):
    other = [
        rows
        for (r, s), rows in samples.items()
        if s == seed and r.resolve() != root.resolve() and len(rows)
    ]
    nets = {}
    if other:
        data = np.vstack(other)
        nets["away"] = fit(data, seed)
        nets["shuffled"] = fit(data, seed, shuffle=True)
    if len(samples[root, seed]):
        nets["home"] = fit(samples[root, seed], seed)
    return nets


def detect(model, global_model, image, nets):
    masks = {}
    for palette, local in ((global_model, False), (model, True)):
        field = palette.field(image)
        if (peaks(field) > palette.limits).any():
            if local:
                masks.update(outlines(field, nets))
            else:
                masks["global_direct"] = outlines(field, {})["direct"]
    return masks


def review(root, previous, models, samples, shared=None):
    from localization_metrics import load_mask

    from .data import read

    paths = sorted(root.glob("test/*/*.png"))
    result = {}
    for seed, methods in previous.items():
        priors = methods["pair_transfer"]
        records = {key: list(priors) for key in METHODS}
        nets = networks(samples, root, seed)
        if shared and seed in shared:
            nets["shared"] = shared[seed]
        for i, (path, row) in enumerate(zip(paths, priors, strict=True)):
            good, logical, area, actual, _ = row
            if area:
                continue
            image = read(path)
            masks = detect(*models, image, nets)
            if masks:
                truth = (
                    np.zeros(image.shape[:2], bool)
                    if good
                    else load_mask(root, path.parent.name, path, image.shape[:2])
                )
                for name, mask in masks.items():
                    records[name][i] = (
                        good,
                        logical,
                        mask.sum(),
                        actual,
                        (mask & truth).sum(),
                    )
        result[seed] = records
    return result


def extend(previous):
    from .data import load_normals

    models = {}
    samples = {}
    for root, results in previous.items():
        train = load_normals(root / "train/good")
        validation = load_normals(root / "validation/good")
        local = Palette.learn(train, validation)
        whole = Palette.learn(train, validation, side=max(train.shape[1:3]))
        models[root] = local, whole
        for seed in results:
            samples[root, seed] = examples(local, train, seed)
        del train, validation
    shared = pooled(samples)
    return {
        root: review(root, results, models[root], samples, shared)
        for root, results in previous.items()
    }


def pooled(samples):
    """Fit one set of weights per seed for all collections."""
    result = {}
    for seed in sorted({s for _, s in samples}):
        rows = [x for (_, s), x in samples.items() if seed == s and len(x)]
        if rows:
            result[seed] = fit(np.vstack(rows), seed)
    return result
