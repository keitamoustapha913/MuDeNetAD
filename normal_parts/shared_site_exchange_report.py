"""Compare equal-size pools of potential patch correspondences across products."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_site_exchange import describe, match, routes, surprise, unexpected
from .shared_witness import heat
from .shared_witness_audit import dataset, original, results, whiten


def evaluate(root, data):
    t, v, q, actual, area, labels = data
    fit, reference, calibration = t[:-128], t[-128:-64], t[-64:]
    center = fit.mean((0, 2), keepdim=True)
    scale = fit.std((0, 2), keepdim=True).clamp_min(3)

    def encode(x):
        return describe((x - center) / scale)

    train = encode(fit)
    bank = encode(reference)
    query = encode(torch.cat([calibration, v, q]))
    for seed in (42, 7):
        values = {}
        prefix = f"{root.name} net{seed}"
        net, choices = routes(train, seed)
        loss = surprise(net, query)
        spatial = unexpected(loss[64:], loss[:64])
        for key, sites in choices.items():
            e, source = match(bank, query, sites)
            same = source[64 : 64 + len(v)] == sites[:, 0]
            print(
                prefix,
                key,
                "healthy",
                round(float(e[64 : 64 + len(v)].square().mean()), 6),
                round(float((~same).float().mean()), 4),
                flush=True,
            )
            adjusted = whiten(e[:64], e[64:])
            for name, x in [(key, e[64:]), (key + "_white", adjusted)]:
                hv, hq = heat(x).split([len(v), len(q)])
                values[name] = original(hv, hq)
            if key == "learned":
                for method, signal in [
                    ("address", spatial),
                    ("joint", torch.cat([adjusted, spatial], 1)),
                ]:
                    hv, hq = heat(signal).split([len(v), len(q)])
                    values[method] = original(hv, hq)
        print(*results(prefix, values, actual, area, labels), sep="\n", flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        evaluate(root, dataset(root))
