"""Check whether inventory evidence helps with a common healthy alarm budget."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_patch_tally import Tally, learn
from .shared_site_exchange import describe, match, routes
from .shared_tally_gate import combinations, gate, ranking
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
    archive = Path("shared_patch_tally_results.txt").read_text().splitlines()
    for seed in (42, 7):
        prefix = f"{root.name} net{seed}"
        _, choices = routes(train, seed)
        e, _ = match(bank, query, choices["learned"])
        adjusted = whiten(e[:64], e[64:])
        prior = original(*heat(adjusted).split([len(v), len(q)]))
        values = {"learned_white": prior}
        local = heat(whiten(e[:32], e[32:]))
        for key, net in zip(("initial", "stable"), learn(train, seed)):
            with torch.no_grad():
                model = Tally(net(bank))
                totals, s = model.scores(net(query))
            old = heat((s[64:] / s[:64].mean().clamp_min(1e-8))[:, None].sqrt())
            old_count = original(*old.split([len(v), len(q)]))
            silent = ~prior[2].flatten(1).any(1)[:, None, None]
            values[key + "_fallback"] = tuple(
                torch.where(silent, y, x) for x, y in zip(prior, old_count)
            )
            tally = heat((s[32:] / s[:32].mean().clamp_min(1e-8))[:, None].sqrt())
            for method, (maps, score) in combinations(
                local, tally, totals[32:], 32
            ).items():
                if method == "match" and key == "initial":
                    continue
                name = key + "_" + method
                values[name] = gate(maps, score, len(v))
                print(
                    prefix,
                    name,
                    "rank",
                    *ranking(score[len(v) :], values[name][1], labels, actual),
                    flush=True,
                )
        lines = results(prefix, values, actual, area, labels)
        for line in lines:
            if (
                line.split()[2]
                in ("learned_white", "initial_fallback", "stable_fallback")
                and line not in archive
            ):
                raise ValueError(f"Archived baseline changed: {line}")
        print(*lines, sep="\n", flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        evaluate(root, dataset(root))
