"""Learn material identity from the locations of patches in healthy photos."""

import cv2 as cv
import numpy as np
import torch

from . import change_regions


def patch_stats(im):
    b, g, r = cv.split(im.astype("f"))
    v = np.dstack([(b + g + r) / 3, r - g, g - b])
    tex = np.dstack([v, abs(v - cv.blur(v, (3, 3))), abs(v - cv.blur(v, (9, 9)))])
    out = []
    for w in [7, 15, 31]:
        m = cv.blur(tex, (w, w))[::4, ::4]
        sd = np.sqrt((cv.blur(tex * tex, (w, w))[::4, ::4] - m * m).clip(0))
        out.extend([m, sd])
    return np.dstack(out)


def learn(train, areas, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for im in train:
        f = patch_stats(im)
        rows.append(
            [
                v[rng.integers(len(v), size=384)]
                for area in areas
                for v in [f[area[::4, ::4]]]
            ]
        )
    x = torch.from_numpy(
        np.stack(rows).transpose(1, 0, 2, 3).reshape(len(areas), -1, f.shape[-1])
    )
    mu = x.mean((0, 1))
    sd = x.std((0, 1)).clamp_min(0.01)
    x = (x - mu) / sd
    nn = torch.nn
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Linear(f.shape[-1], 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, len(areas)),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        for _ in range(800):
            sample = x[:, torch.randint(x.shape[1], (256,))].flatten(0, 1)
            loss = nn.functional.cross_entropy(
                model(sample), torch.arange(len(areas)).repeat_interleave(256)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def pred(im):
        return model((torch.from_numpy(patch_stats(im)) - mu) / sd).softmax(-1).numpy()

    return pred


def disagreement(prob, areas):
    for i, area in enumerate(areas):
        score = (1 - prob[..., i]) * area[::4, ::4]
        _, _, stats, _ = cv.connectedComponentsWithStats((score > 0.5).astype("B"))
        yield score, stats[1:, cv.CC_STAT_AREA].max(initial=0)


def expand(previous, proposed):
    return 0 < previous and proposed > 1.5 * previous


def calibrate(classify, areas, valid):
    limits = np.max(
        [[size for _, size in disagreement(classify(im), areas)] for im in valid],
        axis=0,
    )

    def proposals(im):
        scores = list(disagreement(classify(im), areas))
        for margin in (1, 3):
            candidate = np.zeros(areas[0].shape, bool)
            for (score, size), limit in zip(scores, limits):
                if size > margin * limit:
                    candidate |= cv.resize(score, candidate.shape[::-1]) > 0.5
            yield candidate

    return proposals


def fit_images(train, valid, seed=42, *, audit=False, areas=None):
    if min(len(train), len(valid)) < 5:
        return None
    if areas is None:
        areas = change_regions.stable(train)
    areas = [a for a in areas if a[::4, ::4].any()]
    if len(areas) < 2:
        return None
    proposals = calibrate(learn(train, areas, seed), areas, valid)
    if audit:
        return proposals

    def revise(im, prior):
        if not prior.any():
            return prior
        _, candidate = proposals(im)
        return candidate if expand(prior.sum(), candidate.sum()) else prior

    return revise
