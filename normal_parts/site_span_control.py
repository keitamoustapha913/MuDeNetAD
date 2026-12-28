"""Cross-check whether normal partners are predictive using archived healthy measurements."""

import json
import lzma

import numpy as np

from .site_span_partner import fit_partner, predict


def evaluate(pairs, seed):
    pairs = np.asarray(pairs)
    rng = np.random.default_rng(seed)
    errors = []
    for test in np.array_split(rng.permutation(len(pairs)), 5):
        train = np.delete(pairs, test, axis=0)
        clean = pairs[test]
        random = rng.permutation(train.ravel()).reshape(train.shape)
        estimates = [predict(fit_partner(x, seed), clean) for x in (train, random)]
        typical = np.median(np.sort(train, axis=1), axis=0)
        nearest = abs(clean[..., None] - typical).argmin(-1)
        estimates.append(typical[1 - nearest[:, ::-1]])
        errors.append(abs(np.stack(estimates, axis=-1) - clean[..., None]))
    return np.concatenate(errors).mean((0, 1))


if __name__ == "__main__":
    with lzma.open("normal_parts_extent_dense.xz") as f:
        data = json.load(f)
    for name, row in data.items():
        for seed in (42, 7):
            if str(seed) in row:
                pairs = np.array([v[1][:2] for v in row[str(seed)]["validation"]])
                print(name, seed, len(pairs), evaluate(pairs, seed), flush=True)
