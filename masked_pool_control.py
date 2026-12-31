"""Known-answer test where distant colored patches are paired or independent."""

import json

import numpy as np
import torch

from masked_pool import MaskedPool


def samples(paired, seed=100):
    rng = np.random.default_rng(seed)
    data = rng.normal(0.5, 0.015, (320, 16, 24, 3)).astype("f")
    source = rng.uniform(-0.35, 0.35, (320, 1, 1, 3)).astype("f")
    target = source[..., ::-1].copy()
    if not paired:
        target = np.roll(target, 1, axis=0)
    data[:, 2:7, 2:7] += source
    data[:, 9:14, 17:22] += target
    return data


@torch.no_grad()
def probe(net, data):
    target = torch.zeros(16, 24, dtype=torch.bool)
    target[9:14, 17:22] = True
    hidden = target.flatten()
    x = (torch.from_numpy(data).flatten(1, 2) - net.mean) / net.scale
    pred = net(x, ~hidden)[:, hidden]
    correct = x[:, hidden]
    mismatch = correct.roll(1, 0)
    error = (pred - correct).square().mean((1, 2))
    broken = (pred - mismatch).square().mean((1, 2))
    labels = net.groups()
    roles = []
    for region in [labels[2:7, 2:7], labels[9:14, 17:22]]:
        sizes = np.bincount(region.ravel())
        roles.append([int(sizes.argmax()), int(sizes.max())])
    return {
        "roles": roles,
        "mse": error.mean().item(),
        "mean_mse": correct.square().mean().item(),
        "mismatch_mse": broken.mean().item(),
        "correct_preferred": int((error < broken).sum()),
        "total": len(data),
    }


def run():
    output = {}
    for paired in [True, False]:
        train = samples(paired)[:240]
        test = samples(True, seed=123)[:80]
        for seed in [42, 7]:
            net = MaskedPool.fit(train, seed)
            output[f"{paired}_{seed}"] = probe(net, test)
    return output


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(run(), allow_nan=False))
