"""Find atypical repeat spacing and dimmed texture in healthy inventory coordinates."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_rhythm import BANDS, clusters, outlines, spectrum


def describe(image, row):
    # Sample cross sections along the dominant direction of repetition.
    points = row.center + row.axes[0] * row.offsets[:, None]
    coords = points[:, None] + np.arange(-6, 7)[:, None] * row.axes[1]
    samples = cv.remap(
        cv.cvtColor(image, cv.COLOR_BGR2GRAY), coords.astype("f"), None, cv.INTER_LINEAR
    ).astype("f")
    return row.band, float(samples.mean()), float(samples.std())


def patterns(image, depth, width):
    field = spectrum(image)
    strong = list(clusters(field, depth, width))
    weak = clusters(
        field,
        depth,
        width,
        bands=range(4, 11),
        peak=0.03,
        amplitude=1,
        minimum=8,
        coherence=0.9,
    )
    return strong, [(r, describe(image, r)) for r in weak]


@torch.random.fork_rng(devices=[])
def dim_scores(features, n, seed):
    torch.manual_seed(seed)
    x = torch.tensor(features, dtype=torch.float32)
    bands = nn.functional.one_hot(x[:, 0].long(), BANDS.stop)
    stats = x[:, 1:].clamp_min(0.1).log()
    data = torch.cat([bands, stats - stats[:n].mean(0)], 1)
    net = nn.Sequential(nn.Linear(data.shape[1], 24), nn.SiLU(), nn.Linear(24, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(500):
        normal = data[torch.randint(n, (128,))]
        dim = normal.clone()
        dim[:, -2:] -= torch.rand(128, 1) * 2 + 0.5
        pred = net(torch.cat([normal, dim]))[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(
            pred, torch.arange(256).ge(128).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net(data).detach().numpy()[:, 0]


def warnings(rows, n, held, seed):
    limits = np.zeros(BANDS.stop)
    for strong, _ in rows[:held]:
        for row in strong:
            limits[row.band] = max(limits[row.band], row.score)
    limits = np.maximum(0.4, 1.5 * limits)
    pitches = {}
    for i, (strong, _) in enumerate(rows[held:]):
        row = max(strong, key=lambda r: r.score / limits[r.band], default=None)
        if row is not None and row.score > limits[row.band]:
            pitches[i] = row
    yield "spacing", pitches
    sizes = np.cumsum([len(weak) for _, weak in rows])
    features = [f for _, weak in rows for _, f in weak]
    if not sizes[n - 1]:
        return
    scores = dim_scores(features, int(sizes[n - 1]), seed)
    bands = np.asarray(features)[:, 0].astype(int)
    counts = np.bincount(bands[: sizes[n - 1]], minlength=BANDS.stop)
    for name, keep in [
        ("frequent", counts[bands] >= 8),
        ("all", np.ones(len(scores), bool)),
    ]:
        cutoff = scores[: sizes[held - 1]][keep[: sizes[held - 1]]].max(initial=-np.inf)
        hits = {}
        for i, (_, weak) in enumerate(rows[held:]):
            start = sizes[held + i - 1]
            candidates = [
                (scores[start + j], row)
                for j, (row, _) in enumerate(weak)
                if keep[start + j] and scores[start + j] > cutoff
            ]
            if candidates:
                hits[i] = max(candidates, key=lambda pair: pair[0])[1]
        yield name, hits


def compare(rows, n, held, seed, prior, width, image):
    base = list(prior)
    for name, hits in warnings(rows, n, held, seed):
        masks = list(base)
        for i, row in hits.items():
            masks[i] = outlines(image(i), row, width)[-1]
        if name == "spacing":
            base = masks
        yield name, list(hits), masks


def calibrated(rows, n, held, extra, seed):
    """Check all healthy textures and a dimmed copy at each repeat spacing."""

    def flatten(batch):
        return [f for _, weak in batch for _, f in weak]

    train = flatten(rows[:n]) + extra
    if not train:
        return {}, {}, {}
    healthy = np.asarray(train + flatten(rows[n:held]))
    test = [(i, r, f) for i, (_, weak) in enumerate(rows[held:]) for r, f in weak]
    if not test:
        return {}, {}, {}
    observations = np.asarray([f for _, _, f in test])
    features = np.vstack([healthy, observations, healthy * [1, 0.75, 0.75]])
    scores = dim_scores(features.tolist(), len(train), seed)
    size = len(healthy)
    limits = np.full(BANDS.stop, np.inf)
    contrasts = np.zeros(BANDS.stop)
    for k in np.unique(healthy[:, 0]).astype(int):
        idx = healthy[:, 0] == k
        limits[k] = (scores[:size][idx].max() + scores[-size:][idx].max()) / 2
        contrasts[k] = healthy[idx, 2].min()
    band = observations[:, 0].astype(int)
    margin = scores[size:-size] - limits[band]
    # Require the local contrast itself to fall outside the healthy range.
    low = observations[:, 2] < contrasts[band]

    def choose(values):
        hits = {}
        for j in np.argsort(values):
            if values[j] > 0:
                i, row, _ = test[j]
                hits[i] = row
        return hits

    return (
        choose(scores[size:-size] - scores[:size].max()),
        choose(margin),
        choose(np.where(low, margin, -np.inf)),
    )
