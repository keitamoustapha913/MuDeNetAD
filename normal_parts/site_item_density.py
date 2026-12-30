"""Estimate joint color and texture density inside discovered items."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

METHODS = (
    "gap_reflection",
    "texture_memory",
    "texture_flow",
    "joint_outline",
    "item_density",
)
DISTANCE = np.hypot(*(np.indices((26, 26)) - 12.5))
SUPPORT = DISTANCE < 12
INTERIOR = DISTANCE < 8


def descriptors(patch):
    b, g, r = cv.split(patch.astype("f"))
    color = np.dstack([(b + g + r) / 3, r - g, g - b])
    mean = cv.blur(color, (11, 11))
    fields = [mean, cv.blur(color, (35, 35)) - mean]
    for k in (3, 11):
        deviation = abs(color - cv.blur(color, (k, k)))
        fields.extend(cv.blur(deviation, (w, w)) for w in (13, 35))
    return np.dstack(fields)


def features(patch):
    return descriptors(patch)[12:139:5, 12:139:5]


def samples(image, points, radius, *, spare=True):
    size = 2 * round(radius * 75 / 64) + 1
    patches = []
    for p in (points[:-1] if spare else points):
        crop = cv.getRectSubPix(image, (size, size), tuple(map(float, p[:2])))
        if size != 151:
            crop = cv.resize(crop, (151, 151), interpolation=cv.INTER_AREA)
        patches.append(features(crop)[SUPPORT])
    return np.stack(patches)


class Flow(nn.Module):
    """Affine coupling layers map normal descriptors toward a unit Gaussian."""

    def __init__(self, context_size=0):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Sequential(
                nn.Linear(9 + context_size, 48),
                nn.SiLU(),
                nn.Linear(48, 48),
                nn.SiLU(),
                nn.Linear(48, 18),
            )
            for _ in range(6)
        )
        self.register_buffer(
            "permutations", torch.stack([torch.randperm(18) for _ in self.layers])
        )

    def forward(self, x, context=None):
        jacobian = 0
        for layer, p in zip(self.layers, self.permutations, strict=True):
            left, right = x[..., p].chunk(2, -1)
            inputs = left if context is None else torch.cat([left, context], -1)
            shift, scale = layer(inputs).chunk(2, -1)
            log_scale = 1.5 * scale.tanh()
            x = torch.cat([left, (right - shift) * log_scale.exp()], -1)
            jacobian = jacobian + log_scale.sum(-1)
        return 0.5 * x.square().sum(-1) - jacobian


def fit(bank, seed, steps=1200, *, context=None):
    x = torch.from_numpy(bank.reshape(-1, 18))
    sd = x.std(0).clamp_min(1e-6)
    mean = x.mean(0)
    x = (x - mean) / sd
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Flow(0 if context is None else context.shape[-1])
        opt = torch.optim.AdamW(model.parameters(), lr=0.002)
        for _ in range(steps):
            ids = torch.randint(len(x), (384,))
            batch = x[ids]
            conditions = None if context is None else context[ids % len(context)]
            loss = model(batch + 0.03 * torch.randn_like(batch), conditions).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval(), mean, sd


def fields(bank, query, active, seed):
    from scipy.spatial import cKDTree

    model, mean, sd = fit(bank, seed)
    x = bank.reshape(-1, 18)
    scale = x.std(0).clip(1e-6)
    tree = cKDTree(x / scale)
    halo = cv.dilate(INTERIOR.astype("B"), np.ones((3, 3), "B")) > 0
    values = query[:, :, halo[SUPPORT]]
    distances = tree.query(values / scale, k=3, eps=0.5, workers=2)[0]
    memory = np.sqrt(np.mean(distances**2, axis=-1))
    inputs = (torch.from_numpy(values) - mean) / sd
    with torch.no_grad():
        neural = torch.cat([model(chunk) for chunk in inputs.split(8)]).numpy()
    out = np.zeros((*query.shape[:2], 26, 26, 2), "f")
    out[:, :, halo] = np.stack([memory, neural], -1)
    for group in out:
        for image in group:
            cv.blur(image, (3, 3), dst=image)
    out[~active] = 0
    out[:, :, ~INTERIOR] = 0
    return out


def calibrated(scores, count):
    ceiling = scores[:count].max(axis=(0, 1, 2, 3))
    joint = np.min(scores / ceiling.clip(1e-6), axis=-1)
    return np.concatenate([scores, joint[..., None]], axis=-1)


def outline(scores, limit, points, radius, shape, *, contour=None):
    obj, y, x = np.unravel_index(scores.argmax(), scores.shape)
    peak = scores[obj, y, x]
    if peak <= limit:
        return None
    field = scores[obj] if contour is None else contour[obj]
    _, labels = cv.connectedComponents((field > 0.5 * field[y, x]).astype("B"))
    region = labels == labels[y, x]
    scale = round(radius * 75 / 64) / 75
    u, v = points[obj, :2] - 63 * scale
    transform = np.array([[5 * scale, 0, u], [0, 5 * scale, v]], "f")
    return cv.warpAffine(region.astype("f"), transform, shape[::-1]) >= 0.5


def extend(root, previous, mixtures):
    from localization_metrics import load_mask

    from .data import load_normals, read
    from .site_crowd import locate

    result = {
        seed: {key: list(v[METHODS[0]]) for key in METHODS}
        for seed, v in previous.items()
    }
    if not mixtures:
        return result
    paths = sorted(root.glob("test/*/*.png"))
    train = load_normals(root / "train/good")[::3]
    val = load_normals(root / "validation/good")
    for seed, mix in mixtures.items():
        crowd = mix.crowd
        rows = result[seed][METHODS[0]]
        if len(rows) != len(paths):
            raise ValueError("Prediction count differs from test collection")
        ids = [i for i, row in enumerate(rows) if not row[2]]
        if not ids:
            continue

        def describe(images, crowd=crowd):
            pts = locate(crowd.detector, images)
            return np.stack(
                [
                    samples(im, p, crowd.radius)
                    for im, p in zip(images, pts, strict=True)
                ]
            ), pts

        bank, _ = describe(train)
        query, pts = describe([*val, *(read(paths[i]) for i in ids)])
        scores = fields(bank, query, pts[:, :-1, 2] > crowd.limit, seed)
        maps = calibrated(scores, len(val))
        limits = maps[: len(val)].max(axis=(0, 1, 2, 3))
        for n, i in enumerate(ids, len(val)):
            row = rows[i]
            path = paths[i]
            for key, j in zip(METHODS[1:], (0, 1, 2, 2), strict=True):
                mask = outline(
                    maps[n, ..., j],
                    limits[j],
                    pts[n],
                    crowd.radius,
                    train.shape[1:3],
                    contour=maps[n, ..., 0] if key == "item_density" else None,
                )
                if mask is None:
                    continue
                hit = (
                    0
                    if row[0]
                    else (
                        mask & load_mask(root, path.parent.name, path, mask.shape)
                    ).sum()
                )
                result[seed][key][i] = (*row[:2], mask.sum(), row[3], hit)
    return result
