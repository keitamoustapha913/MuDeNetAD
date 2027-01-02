"""Measure sensitivity to copies and localization of real defects separately."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from .shared_patch_tally import Tally, edits, learn, pairs
from .shared_site_exchange import describe, match, routes
from .shared_witness import heat
from .shared_witness_audit import dataset, original, results, whiten


def probes(prefix, model, v, ref):
    limit = model.scores(ref)[0].quantile(0.95)
    v = v.repeat(8, 1, 1)
    for width in (2, 4, 6):
        a, b = pairs(len(v), width, torch.Generator().manual_seed(101 + width))
        moved, duplicate = edits(v, a, b)
        m, _ = model.scores(moved)
        torch.testing.assert_close(m, model.scores(v)[0])
        d, signal = model.scores(duplicate)
        peak = (signal.argmax(1)[:, None] == b).any(1)
        print(
            prefix,
            "probe",
            width,
            len(v),
            int((m > limit).sum()),
            int((d > limit).sum()),
            int((d > m + 1e-8).sum()),
            int((peak & (d > limit)).sum()),
            flush=True,
        )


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
    archive = Path("shared_site_exchange_results.txt").read_text().splitlines()
    for seed in (42, 7):
        prefix = f"{root.name} net{seed}"
        _, choices = routes(train, seed)
        e, _ = match(bank, query, choices["learned"])
        adjusted = whiten(e[:64], e[64:])
        values = {"learned_white": original(*heat(adjusted).split([len(v), len(q)]))}
        for key, net in zip(("initial", "stable"), learn(train, seed)):
            with torch.no_grad():
                model = Tally(net(bank))
                ref, valid, test = net(query).split([64, len(v), len(q)])
            probes(prefix + " " + key, model, valid, ref)
            totals, s = model.scores(torch.cat([valid, test]))
            ref_totals, ref_signal = model.scores(ref)
            s = s / ref_signal.mean().clamp_min(1e-8)
            hv, hq = heat(s[:, None].sqrt()).split([len(v), len(q)])
            values[key] = original(hv, hq)
            score, proposal, _ = values[key]
            alarm = totals[len(v) :] > ref_totals.quantile(0.95)
            values[key + "_total"] = score, proposal, proposal & alarm[:, None, None]
            a, b, c = values["learned_white"]
            f, g, h = values[key]
            fallback = ~c.flatten(1).any(1)[:, None, None]
            values[key + "_fallback"] = tuple(
                torch.where(fallback, y, x) for x, y in zip((a, b, c), (f, g, h))
            )
        lines = results(prefix, values, actual, area, labels)
        if lines[0] not in archive:
            raise ValueError(lines[0])
        print(*lines, sep="\n", flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for root in map(Path, sys.argv[1:]):
        evaluate(root, dataset(root))
