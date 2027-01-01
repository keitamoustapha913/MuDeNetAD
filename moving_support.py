"""Use distances to healthy crops to check the pair network's confidence."""

import numpy as np
import torch
from scipy.spatial.distance import cdist

from moving_pair import PairReview, conflict, crops, logits


@torch.no_grad()
def features(net, x, shapes):
    t = torch.from_numpy(x.reshape(-1, 1, 24, 64))
    enc = net[:-1]
    h = ((enc(t) + enc(t.flip(-2))) / 2).numpy()
    return {
        "hidden": h,
        "gray": t.flatten(1).numpy(),
        "shape": np.array(shapes).reshape(-1, 2),
    }


def support(x, bank, role):
    # Compare each candidate to its five closest examples from either group.
    dist = [np.sort(cdist(x, g), axis=1)[:, :5].mean(1) for g in bank]
    near, far = dist[role], dist[1 - role]
    return float((far / (near + far + 1e-10)).min()), float(near.max())


class SupportedPair(PairReview):
    def __init__(self, data, seed):
        super().__init__(data, seed)
        if self.sizes is None:
            return
        x, shapes = data[2:]
        z = logits(self.net, x)
        split = np.signbit(z[:, 0]) != np.signbit(z[:, 1])
        ids = (z[split] > 0).flatten()
        self.banks = {
            name: [f[~ids], f[ids]]
            for name, f in features(self.net, x[split], shapes[split]).items()
        }

    def scores(self, image):
        parts = self.space.extract(image)[1][:2]
        if len(parts) < 2 or self.sizes is None:
            return {}
        x = crops(image, parts, self.span)
        z = logits(self.net, x)
        raw = float(conflict(z)[0])
        if not raw:
            return {}
        role = int(z[0, 0] > 0)
        values = {"raw": raw, "role" + str(role): raw}
        for name, f in features(self.net, x, [p[1:3] for p in parts]).items():
            v, d = support(f, self.banks[name], role)
            values[name] = v
            values[name + "_density"] = raw / (d + 1e-6)
            values[name + "_local"] = raw * max(0.0, 2 * v - 1) / (d + 1e-6)
            values[name + "_margin"] = raw * max(0.0, 2 * v - 1)
        return values

    def calibrate(self, images):
        self.limits = {}
        for image in images:
            for k, v in self.scores(image).items():
                self.limits[k] = max(self.limits.get(k, 0), v)

    def refine(self, image, prior):
        if prior.any():
            return prior
        accepted = decisions(self.scores(image), self.limits)
        return (
            self.measure(image)[1]
            if accepted & (1 << METHODS.index("union"))
            else prior
        )


METHODS = (
    "raw",
    "role",
    "gray",
    "hidden",
    "shape",
    "gray_margin",
    "hidden_margin",
    "shape_margin",
    "hidden_density",
    "gray_density",
    "shape_density",
    "hidden_local",
    "gray_local",
    "shape_local",
    "union",
)


def decisions(values, limits):
    accepted = {k for k, v in values.items() if v > limits.get(k, 0)}
    if accepted & {"role0", "role1"}:
        accepted.add("role")
    if accepted & {"raw", "hidden_density"}:
        accepted.add("union")
    return sum(1 << i for i, name in enumerate(METHODS) if name in accepted)


def compact(results):
    out = {}
    for seed, rows in results.items():
        limits = {}
        for k, r in rows.items():
            if k.startswith("validation/"):
                for name, v in r.items():
                    limits[name] = max(limits.get(name, 0), v)
        out[seed] = [limits, {k: decisions(v, limits) for k, v in rows.items()}]
    return out
