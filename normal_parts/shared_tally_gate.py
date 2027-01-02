"""Calibrate combined anomaly evidence once, with separate normal reference photos."""

import math

import torch


def limit(healthy, rate=0.05):
    # A test score must strictly exceed this order statistic to raise an alarm.
    rank = math.ceil((len(healthy) + 1) * (1 - rate))
    if rank > len(healthy):
        return healthy.new_tensor(float("inf"))
    return healthy.kthvalue(rank).values


def scale_maps(raw, n):
    normalized = raw / raw[:n].mean(0).clamp_min(0.1)
    peak = normalized.flatten(1).amax(1)
    return normalized / peak[:n].median().clamp_min(1e-6)


def combinations(local, tally, totals, n):
    a = scale_maps(local, n)
    b = scale_maps(tally, n)
    g = totals / totals[:n].median().clamp_min(1e-6)
    maps = {
        "match": a,
        "count": b,
        "either": torch.maximum(a, b),
        "agreement": (a * b).sqrt(),
    }
    pairs = {k: (x, x.flatten(1).amax(1)) for k, x in maps.items()}
    pairs["total"] = (b, g)
    pairs["weighted"] = (a, a.flatten(1).amax(1) * g.sqrt())
    return {k: (x[n:], y[n:]) for k, (x, y) in pairs.items()}


def gate(maps, score, n):
    threshold = limit(score[:n])
    cutoff = limit(maps[:n].flatten(1).amax(1)) * 0.25
    proposal = maps[n:] > cutoff
    alarm = score[n:] > threshold
    return maps[n:], proposal, proposal & alarm[:, None, None]


def ranking(score, proposal, labels, actual):
    # Evaluation only. Never return a cutoff or feed this into gate().
    healthy = score[labels == "good"]
    higher = (healthy[:, None] >= score[None, :]).sum(0)
    touches = (proposal & torch.as_tensor(actual > 0)).flatten(1).any(1)
    return [
        int(
            (
                (higher <= len(healthy) // 20)
                & touches
                & torch.as_tensor(labels == kind)
            ).sum()
        )
        for kind in ("logical_anomalies", "structural_anomalies")
    ]
