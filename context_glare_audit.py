"""Recount healthy alarms, physical overlap and changes to prior color warnings."""

from pathlib import Path

from context_density_audit import summarize, supplement
from moving_evidence_audit import baseline, load
from normal_parts.live_evaluate import report


def records(data, truth):
    if len(data) != len(truth) or {item[0] for item in data} != truth.keys():
        raise ValueError("Different products")
    out = {}
    for product, actual, runs in data:
        if actual != truth[product] or set(runs) != {"0", "42", "7"}:
            raise ValueError("Different coverage")
        for seed, (peak, level, limit, groups) in runs.items():
            if limit < 0 or level > peak:
                raise ValueError("Invalid calibration")
            for label, alerts in zip(("peak", "mass", "both"), groups, strict=True):
                if not alerts.keys() <= actual.keys() or any(
                    v[0] != actual[k] or not 0 <= v[1] <= min(v[0], v[2])
                    for k, v in alerts.items()
                ):
                    raise ValueError("Invalid counts")
                if label == "both":
                    for k, v in alerts.items():
                        if any(
                            k not in g or v[1] > g[k][1] or v[2] > g[k][2]
                            for g in groups[:2]
                        ):
                            raise ValueError("Joint warning exceeds constituent")
                out.setdefault((seed, label), {})[product] = {
                    k: alerts.get(k, [n, 0, 0]) for k, n in actual.items()
                }
    return out


def prior(seed):
    [item] = load(f"context_palette_merge_{seed}.txt")
    product, s, base, changes = item
    if str(s) != seed:
        raise ValueError("Different seed")
    return product, base | {k: v[5] for k, v in changes.items()}


def audit(data):
    truth = baseline(Path("paired_fresh_42.txt").read_text().splitlines())
    for (model, label), products in records(data, truth).items():
        result = report(products)
        for p, row in result["products"].items():
            yield model, label, p, *summarize(row)
        yield model, label, "all", *summarize(result["all"])
        for seed in ("42", "7") if model == "0" else (model,):
            product, before = prior(seed)
            alerts = products[product]
            for mode, merged in [
                ("fallback", supplement(before, alerts)),
                ("priority", supplement(alerts, before)),
            ]:
                yield (
                    model,
                    label,
                    mode + seed,
                    *summarize(report({product: merged})["all"]),
                )


if __name__ == "__main__":
    for row in audit(load("context_glare_results.txt")):
        print(*row)
