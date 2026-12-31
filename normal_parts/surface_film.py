"""Learn partial occlusion from translucent overlays on normal material crops."""

import cv2 as cv
import numpy as np
import torch


def overlay(patch, other, rng, *, soften=True, lighten=True):
    n = len(patch)
    center = tuple(rng.uniform(0.25, 0.75, 2) * n)
    shape = tuple(rng.uniform([0.45, 0.17], [1.8, 0.90]) * n)
    corners = cv.boxPoints((center, shape, rng.uniform(0, 180)))
    mask = np.zeros((n, n), "f")
    cv.fillConvexPoly(mask, np.int32(np.rint(corners * 16)), 1, shift=4)
    alpha = cv.GaussianBlur(mask, (9, 9), rng.uniform(0.35, 1.8))
    # A translucent layer softens fine detail while retaining underlying color.
    smooth = cv.GaussianBlur(patch.astype("f"), (13, 13), rng.uniform(0.5, 3.0))
    if not soften:
        smooth = patch.astype("f")
    tint = rng.uniform(140, 255) + rng.normal(0, 7, 3)
    film = smooth + (tint - smooth) * rng.uniform(0.06, 0.42)
    if not lighten:
        film = smooth.copy()
    film += rng.normal(0, rng.uniform(0, 3), (n, n, 1))
    return np.uint8(np.clip(patch + (film - patch) * alpha[..., None], 0, 255)), mask


def controls(images, region, seed=13, **options):
    """Render one complete overlay inside each held-out image, with its mask."""
    rng = np.random.default_rng(seed)
    y, x = np.where(region)
    size = min(160, *region.shape)
    for image in images:
        i = rng.integers(len(y))
        v, u = np.clip(
            (y[i] - size // 2, x[i] - size // 2), 0, np.array(region.shape) - size
        )
        window = np.s_[v : v + size, u : u + size]
        changed = image.copy()
        truth = np.zeros(region.shape, bool)
        changed[window], truth[window] = overlay(image[window], None, rng, **options)
        yield changed, truth


def layers(field):
    return [cv.blur(field, (w, w)) for w in (3, 9, 17, 31)]


def localize(field, layer, limit, shape):
    peak = layer.argmax()
    if layer.flat[peak] <= limit:
        return np.zeros(shape, bool)
    # Keep only the positive region supporting the abnormal peak.
    _, labels = cv.connectedComponents(np.uint8(field > 0))
    j = labels.flat[peak]
    if not j:
        return np.zeros(shape, bool)
    return (
        cv.resize(np.uint8(labels == j), shape[::-1], interpolation=cv.INTER_NEAREST)
        > 0
    )


def calibrate(normals, synthetic):
    limits = np.max([[a.max() for a in layers(f)] for f in normals], axis=0)
    scores = []
    for field, truth in synthetic:
        values = []
        for layer, limit in zip(layers(field), limits, strict=True):
            result = localize(field, layer, limit, truth.shape)
            values.append(
                2 * (result & truth).sum() / max(1, result.sum() + truth.sum())
            )
        scores.append(values)
    return limits, np.mean(scores, axis=0)


def verifier(normals, synthetic, region, seed):
    """Learn which high responses are unusual for their immediate surroundings."""
    z = np.stack(normals)
    mu = cv.blur(z.mean(0), (17, 17))
    sd = np.sqrt(np.maximum(cv.blur((z * z).mean(0), (17, 17)) - mu * mu, 1))
    rng = np.random.default_rng(seed)

    def embed(f):
        normalized = (f - mu) / sd
        return np.stack(
            [cv.blur(x, (w, w)) for w in (3, 17, 31) for x in (f, normalized)], -1
        )

    def sample(f, m):
        a = embed(f)[m]
        return a[rng.integers(len(a), size=256)]

    altered = [sample(f, t[::2, ::2]) for f, t in synthetic if t[::2, ::2].any()]
    ordinary = []
    for f in normals:
        active = region[::2, ::2] & (f > -4)
        if active.any():
            ordinary.append(sample(f, active))
    if not ordinary or not altered:
        return None
    n = min(len(ordinary), len(altered))
    x = torch.tensor(np.stack([np.concatenate(a[:n]) for a in (ordinary, altered)]))
    center = x.mean((0, 1))
    scale = x.std((0, 1)).clamp_min(0.01)
    x = (x - center) / scale
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = torch.nn.Sequential(
            torch.nn.Linear(6, 16), torch.nn.SiLU(), torch.nn.Linear(16, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(400):
            pred = net(x[:, torch.randint(x.size(1), (256,))])
            loss = (
                torch.nn.functional.softplus(pred[0]).mean()
                + torch.nn.functional.softplus(-pred[1]).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def infer(f):
        z = np.full_like(f, -20)
        inside = f > 0
        z[inside] = (
            net((torch.from_numpy(embed(f)[inside]) - center) / scale).flatten().numpy()
        )
        return z

    return infer


def decision(normals, synthetic, region, seed):
    limits, quality = calibrate(normals, synthetic)
    idx = int(quality.argmax())
    verify = verifier(normals, synthetic, region, seed)
    if quality[idx] <= 0 or verify is None:
        return None
    threshold = max(verify(f).max() for f in normals)

    def predict(f, *, verify_location=True):
        result = localize(f, layers(f)[idx], limits[idx], region.shape)
        if (
            verify_location
            and result.any()
            and verify(f)[result[::2, ::2]].max() <= threshold
        ):
            result.fill(False)
        return result

    return predict


def fit_one(train, valid, region, seed):
    from . import blemish

    net = blemish.learn(train, region, seed, damage=overlay)

    def field(im):
        return blemish.field(net, region, im)[::2, ::2].copy()

    rule = decision(
        [field(im) for im in valid],
        [(field(im), truth) for im, truth in controls(valid, region)],
        region,
        seed,
    )
    if rule is None:
        return None
    return lambda image, **options: rule(field(image), **options)


def consensus(models, image, prior):
    if prior.any():
        return prior
    first, second = models
    a = first(image)
    if not a.any():
        return prior
    b = second(image)
    return a | b if (a & b).any() else prior


def fit_images(train, valid):
    from . import blemish

    region = blemish.region(train)
    if region is None:
        return None
    models = [fit_one(train, valid, region, s) for s in (42, 7)]
    if None in models:
        return None
    return lambda image, prior: consensus(models, image, prior)
