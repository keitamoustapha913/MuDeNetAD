"""Learn local distributions of hidden features from a shared surface network."""

import cv2 as cv
import numpy as np
import torch
from torch.nn.functional import pad

from .data import read
from .edge_search import outlines
from .surface_coherence import describe

TILE = 12


@torch.no_grad()
def embed(image, model):
    net, mu, sd = model
    features = torch.from_numpy(describe(image, True))
    return net[:-1]((features - mu) / sd)


def tiles(z, k):
    """Replicate partial boundary tiles and group spatial samples per tile."""
    h, w, c = z.shape
    padded = pad(z.permute(2, 0, 1), (0, -w % k, 0, -h % k), mode="replicate")
    grid = padded.permute(1, 2, 0).reshape((h + k - 1) // k, k, (w + k - 1) // k, k, c)
    return grid.transpose(1, 2).reshape(-1, k * k, c)


def fit_local(stream, k=TILE):
    """Accumulate second moments without keeping all reference arrays."""
    total = cross = 0
    n = 0
    shape = None
    for z in stream:
        if shape is not None and z.shape != shape:
            raise ValueError("Reference dimensions changed")
        shape = z.shape
        x = tiles(z, k)
        n += x.size(1)
        total = total + x.sum(1, keepdim=True)
        cross = cross + x.transpose(1, 2).bmm(x)
    if not n:
        raise ValueError("Missing healthy features")
    mu = total / n
    cov = cross / n - mu.transpose(1, 2).bmm(mu)
    ridge = cov.diagonal(dim1=1, dim2=2).mean().clamp_min(1e-5) * 0.01
    precision = torch.linalg.inv(cov + ridge * torch.eye(mu.size(-1), dtype=mu.dtype))
    return shape, k, mu, precision


def distance(z, params):
    """Map each feature vector's Mahalanobis distance back to its grid point."""
    shape, k, mu, precision = params
    if z.shape != shape:
        raise ValueError("Image dimensions changed")
    h, w, _ = shape
    x = tiles(z, k) - mu
    dist = (x.bmm(precision) * x).sum(2).clamp_min(0).sqrt()
    grid = dist.reshape((h + k - 1) // k, (w + k - 1) // k, k, k).transpose(1, 2)
    return grid.reshape(h + (-h % k), w + (-w % k))[:h, :w].numpy()


def fields(raw):
    return [cv.blur(raw, (k, k)) for k in (3, 9)]


def limits(cal):
    values = [[float(a.max()) for a in fields(row)] for row in cal]
    if not values:
        raise ValueError("Missing validation photos")
    return np.max(values, axis=0)


def candidate(raw, thresholds, shape):
    small, large = fields(raw)
    peaks = [float(a.max()) for a in (small, large)]
    if peaks[1] <= thresholds[1]:
        return None
    # A whitened 64-channel vector has expected squared length at most 64
    # on the regularized reference fit. Remove that scale before outlining.
    excess = (large - 8).clip(0)
    if excess.max() <= 0:
        return None
    return peaks, list(outlines(excess, np.ones(shape, bool)))


def accept(peaks, thresholds):
    """Require a small-window alarm and a 25% margin on the broad response."""
    return peaks[0] > thresholds[0] and peaks[1] > 1.25 * thresholds[1]


def learn(root, model):
    """Fit from normal photos only, using one of the shared_edges.fit models."""
    files = sorted((root / "train/good").glob("*.png"))[::5]
    params = fit_local(embed(read(p), model) for p in files)

    def score(im):
        return distance(embed(im, model), params)

    thresholds = limits(
        score(read(p)) for p in sorted((root / "validation/good").glob("*.png"))
    )

    def predict(im, previous):
        if previous.any():
            return previous
        result = candidate(score(im), thresholds, im.shape[:2])
        if result is None or not accept(result[0], thresholds):
            return previous
        return result[1][1]

    return predict


def consensus(predictors, seed):
    """Both fits must raise an alarm. Use the requested fit for the outline."""
    if set(predictors) != {"42", "7"} or seed not in (42, 7):
        raise ValueError("Expected seeds 42 and 7")

    def predict(im, previous):
        if previous.any():
            return previous
        selected = predictors[str(seed)](im, previous)
        if (
            selected.any()
            and predictors["7" if seed == 42 else "42"](im, previous).any()
        ):
            return selected
        return previous

    return predict


def learn_all(roots, seed, *, healthy_limits=False):
    """Fit the shared networks once and apply the two optional stages in order."""
    from . import edge_search, shared_edges

    roots = tuple(roots)
    discovered, models = shared_edges.fit(roots)
    predictors = {}
    for root in roots:
        if healthy_limits:
            from . import edge_reference

            params, profile = edge_reference.reference(root, models)
            check = edge_reference.inspector(
                models, params, profile, seed, "broad_fence"
            )
        else:
            check = consensus({s: learn(root, m) for s, m in models.items()}, seed)
        if not discovered[root]:
            predictors[root] = check
            continue
        region = edge_search.regions(root, discovered[root])["expanded"]
        reference = edge_search.observations(root, models, healthy_only=True)
        search = edge_search.inspector(
            models, reference, region, seed, "agreement", adapt=True
        )

        def predict(image, previous, search=search, check=check):
            return check(image, search(image, previous))

        predictors[root] = predict
    return predictors
