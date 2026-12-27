"""Audit predicted extents with the previous network's frozen admission decisions."""

from statistics import mean

from .block_joint import joint
from .extent_mass_results import read
from .five_product_audit import audit


def replay(data, prior, method, seed, admit=True):
    if data.keys() != prior.keys():
        raise ValueError("Different products")
    out = {}
    for name, d in prior.items():
        n = d["n"]
        scores = joint(d["energy"], d["scores"]["all" + seed], n)["either"]
        accepted = scores[n:] > scores[:n].max()
        if data[name].keys() != d["images"].keys():
            raise ValueError("Different photographs")
        rows = {}
        for (k, (truth, old)), yes in zip(d["images"].items(), accepted, strict=True):
            pair = data[name][k][method + seed]
            h, p = pair
            if not 0 <= h <= min(p, truth):
                raise ValueError("Inconsistent proposal")
            if method == "old" and pair != old["all" + seed][1:]:
                raise ValueError("Baseline did not reproduce")
            rows[k] = [truth, *(pair if yes or not admit else [0, 0])]
        out[name] = rows
    return out


def report(rows):
    by_product = {}
    overall = {}
    for name, group, stats in audit(rows):
        if name == "all":
            overall[group] = stats
        elif group == "logical_anomalies":
            by_product[name] = stats[1]
    return by_product, overall


if __name__ == "__main__":
    prior = read("block_joint")
    data = read("block_extent")
    for seed in ("42", "7"):
        for method in ("old", "wide", "prob", "square", "region", "transfer"):
            proposal, _ = report(replay(data, prior, method, seed, False))
            admitted = replay(data, prior, method, seed)
            means, totals = report(admitted)
            logical = totals["logical_anomalies"]
            print(
                method + seed,
                "proposal/mean",
                round(mean(proposal.values()), 2),
                round(mean(means.values()), 2),
                "miss/alarms",
                *logical[2:4],
                "pooled L S C",
                *[round(t[0], 2) for t in totals.values()],
                "healthy pixels",
                sum(
                    v[2]
                    for d in admitted.values()
                    for k, v in d.items()
                    if k.startswith("good/")
                ),
                "means",
                *[round(v, 2) for v in means.values()],
            )
