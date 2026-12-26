"""Check whether normal patch likelihood can identify unreliable mask proposals."""

from pathlib import Path

import numpy as np

from .agreement_weight import analysis, grid
from .substance_results import read, summarize


def variants(data, normal, offset):
    bits = grid(6)
    if normal["images"].keys() != data.keys():
        raise ValueError("Missing patch scores")
    results = {}
    for k, item in data.items():
        hist = np.asarray(item)
        counts = hist.sum(0)
        shared = bits.T @ (counts[:, None] * bits)
        size = shared.diagonal()
        union = size[:, None] + size[None, :] - shared
        agreement = np.median(
            np.divide(shared, union, out=np.ones_like(union), where=union > 0), axis=1
        )
        if not agreement.any():
            agreement.fill(1.0)
        patches = normal["images"][k][offset : offset + 6]
        if not np.array_equal([v is None for v in patches], size == 0):
            raise ValueError("Mask mismatch")
        if not size.any():
            continue
        scores = np.array([v if v else np.zeros((3, 3)) for v in patches])
        if not np.isfinite(scores).all():
            raise ValueError("Invalid normal density")
        for width, limit in enumerate(normal["limits"]["typical"]):
            for channel in range(3):
                values = scores[:, width, channel]
                for factor in (-1.0, 1.0, 3.0):
                    delta = values - np.median(values[size > 0])
                    weights = agreement * np.exp(
                        np.where(size > 0, factor * delta / limit, 0.0).clip(-2, 2)
                    )
                    chosen = bits @ weights >= 0.4 * weights.sum() - 1e-8
                    results.setdefault((width, channel, factor), {})[k] = [
                        int(hist[1].sum()),
                        int(hist[1, chosen].sum()),
                        int(hist[:, chosen].sum()),
                    ]
    baseline = analysis(data)["median_0.4"]
    return {key: summarize(baseline | rows) for key, rows in results.items()}


if __name__ == "__main__":
    normal = read(Path("normal_parts_agreement_density_42.json.xz"))
    groups = [
        variants(read(Path(f"normal_parts_{name}.json.xz")), normal, i * 6)
        for i, name in enumerate(("detail_votes", "agreement_1000"))
    ]
    for key in groups[0]:
        print(
            key,
            [
                [
                    round(g[key]["structural_anomalies"]["dice"], 3),
                    round(g[key]["structural_anomalies"]["mean"], 2),
                    g[key]["clean"],
                ]
                for g in groups
            ],
        )
