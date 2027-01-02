"""Separate training mix from threshold sensitivity on shared patch maps."""

import numpy as np

from .shared_dense_common import crops, main, train
from .shared_dense_fusion import predict
from .shared_dense_transfer import metrics


def limits(validation):
    strongest = validation.max(axis=(1, 2))
    return np.quantile(strongest, [1, 0.95, 0.9], method="higher")


def run(data, seed):
    groups = {root: crops(x, y, seed) for root, (x, y, _, _) in data.items()}
    common = train(groups, seed)
    for root, (x, y, n, truth) in data.items():
        valid = slice(len(y), len(y) + n)
        local = train({root: groups[root]}, seed)
        for method, field in [
            ("color", x[:, 1]),
            ("shared", predict(common, x)),
            ("local", predict(local, x)),
        ]:
            for level, cut in zip((100, 95, 90), limits(field[valid]), strict=True):
                half = float(cut) / 2
                yield f"{root.name} {seed} {method} {level} {metrics(field[valid.stop :] - half, truth, half)}"


if __name__ == "__main__":
    main(run)
