"""Test joint and separate simulated defect labels with identical evidence."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_patch_heads import features, maps, simulate, train
from .shared_patch_tally import Tally, learn
from .shared_site_exchange import describe, match, routes, surprise
from .shared_tally_gate import gate, ranking, scale_maps
from .shared_witness import heat
from .shared_witness_audit import dataset, results, whiten


def predictions(t, v, q, *, contour=False, extra=None):
    fit, reference, calibration = t[:-128], t[-128:-64], t[-64:]
    center = fit.mean((0, 2), keepdim=True)
    scale = fit.std((0, 2), keepdim=True).clamp_min(3)

    def encode(x):
        return describe((x - center) / scale)

    learning = encode(fit)
    bank = encode(reference)
    fake, target = simulate(fit[:64], 123)
    if extra is None:
        probe, truth = simulate(fit[64:128], 456) if contour else simulate(v, 987)
    else:
        probe, truth = extra
    query = encode(torch.cat([calibration, v, q, fake, probe]))
    for seed in (42, 7):
        classifier, choices = routes(learning, seed)
        e, source = match(bank, query, choices["learned"])
        adjusted = whiten(e[:32], e[32:])
        loss = surprise(classifier, query)
        _, net = learn(learning, seed)
        with torch.no_grad():
            totals, s = Tally(net(bank)).scores(net(query))
        measurements = features(adjusted, source[32:], loss[32:], s[32:], totals[32:])
        n = 32 + len(v) + len(q)
        genuine, synthetic, held = measurements.split([n, len(fake), len(probe)])
        binary = train(synthetic, target, 2, seed)
        separate = train(synthetic, target, 3, seed)
        branch = maps(separate, genuine)
        tests = {
            "stable_match": heat(adjusted[:n]),
            "binary": maps(binary, genuine)[:, 0],
            "copy": branch[:, 0],
            "damage": branch[:, 1],
            "stronger": branch.amax(1),
            "combined": branch.square().sum(1).sqrt(),
        }
        yield seed, tests, binary, separate, held, truth


def evaluate(root, data):
    t, v, q, actual, area, labels = data
    archive = Path("shared_tally_gate_results.txt").read_text().splitlines()
    for seed, tests, binary, separate, held, truth in predictions(t, v, q):
        prefix = f"{root.name} net{seed}"
        values = {}
        for name, raw in tests.items():
            calibrated = scale_maps(raw, 32)[32:]
            score = calibrated.flatten(1).amax(1)
            values[name] = gate(calibrated, score, len(v))
            print(
                prefix,
                name,
                "rank",
                *ranking(score[len(v) :], values[name][1], labels, actual),
                flush=True,
            )
        for name, network in [("binary", binary), ("stronger", separate)]:
            p = maps(network, held).flatten(2)
            peak = p.amax(1).argmax(1)
            which = p.amax(2).argmax(1) + 1
            for kind in (1, 2):
                use = truth.amax(1) == kind
                hit = truth[torch.arange(len(truth)), peak] == kind
                print(
                    prefix,
                    name,
                    "probe",
                    kind,
                    int(use.sum()),
                    int((hit & use).sum()),
                    int(((which == kind) & hit & use).sum())
                    if name == "stronger"
                    else "-",
                    flush=True,
                )
        lines = results(prefix, values, actual, area, labels)
        for line in lines:
            if line.split()[2] == "stable_match" and line not in archive:
                raise ValueError(f"Archived baseline changed: {line}")
        print(*lines, sep="\n", flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        evaluate(root, dataset(root))
