"""Combine inventory and appearance scores using normal calibration only."""

import numpy as np

from .bag_decoder_check import gate
from .bag_flow_results import summarize
from .extent_mass_results import read


def joint(energy, appearance, n):
    raw = np.column_stack([energy, appearance])
    if not 2 <= n < len(raw) or np.any(raw < 0) or not np.isfinite(raw).all():
        raise ValueError("Invalid calibration data")
    logs = np.log(raw.clip(1e-12))
    z = (logs - logs[:n].mean(0)) / logs[:n].std(0).clip(1e-6)
    return {
        "inventory": raw[:, 0],
        "mean": raw[:, 1],
        "sum": z.sum(1),
        "either": z.max(1),
        "both": z.min(1),
    }


def replay(data, previous):
    if data.keys() != previous.keys():
        raise ValueError("Missing product")
    result = {}
    for name, d in data.items():
        n = d["n"]
        out = {}
        for k, values in d["scores"].items():
            rows = {
                key: (truth, {k: [0, p, 0, 0, h, a]})
                for key, (truth, maps) in d["images"].items()
                for p, h, a in [maps[k]]
            }
            for method, score in joint(d["energy"], values, n).items():
                key = k + "_" + method
                out[key] = gate(rows, k, score, n)
                if method in ("inventory", "mean") and out[key] != previous[name][key]:
                    raise ValueError(f"Changed control {name} {key}")
        result[name] = out
    return result


def diagnose(record, method, rule):
    """Separate missed locations, rejected overlaps and poor proposal sizes."""
    n = record["n"]
    values = joint(record["energy"], record["scores"][method], n)[rule]
    limit = values[:n].max()
    missed = rejected = 0
    bounds = []
    proposal = []
    for (name, (truth, maps)), score in zip(
        record["images"].items(), values[n:], strict=True
    ):
        if not name.startswith("logical_anomalies/"):
            continue
        _, hit, area = maps[method]
        if not truth or not 0 <= hit <= min(truth, area):
            raise ValueError("Invalid logical pixel counts")
        missed += int(hit == 0)
        rejected += int(hit > 0 and score <= limit)
        bounds.append(200 * min(truth, area) / (truth + area))
        proposal.append(200 * hit / (truth + area))
    return missed, rejected, float(np.mean(proposal)), float(np.mean(bounds))


if __name__ == "__main__":
    data = replay(read("block_joint"), read("block_alarm"))
    print("method AUROC hits mean alarms misses", *data)
    for k, _, auc, hits, _, mean, alarms in summarize(data):
        groups = [d[k]["metrics"]["logical_anomalies"] for d in data.values()]
        print(
            k,
            round(auc, 2),
            hits,
            round(mean, 2),
            alarms,
            sum(g["misses"] for g in groups),
            *[round(g["mean"], 2) for g in groups],
        )

    for name, row in read("block_joint").items():
        for seed in ("42", "7"):
            print(
                name,
                seed,
                "missed, rejected, proposal, size ceiling",
                diagnose(row, "all" + seed, "inventory"),
            )
