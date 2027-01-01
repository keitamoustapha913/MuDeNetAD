"""Recount masks across matched normal calibration splits."""

from pathlib import Path

from context_density_audit import summarize
from moving_evidence_audit import baseline, load
from normal_parts.live_evaluate import report


def audit(result):
    product, (n, v, h), truth, runs = result
    reference = baseline(Path("paired_fresh_42.txt").read_text().splitlines())
    [(train, valid)] = [
        (a, b) for p, a, b, *_ in load("context_density_results.txt") if product == p
    ]
    if (
        truth != reference[product]
        or (n + h, v) != (train, valid)
        or h != (train + 4) // 5
        or set(runs) != {f"{s}_{r}" for s in (42, 7) for r in ("valid", "extended")}
    ):
        raise ValueError("Incomplete coverage")
    for key, (peak, level, limit, methods) in runs.items():
        if peak < level or limit < 0:
            raise ValueError("Invalid thresholds")
        for label, rows in zip(("peak", "region"), methods, strict=True):
            if not rows.keys() <= truth.keys() or any(
                v[0] != truth[k] for k, v in rows.items()
            ):
                raise ValueError("Unexpected annotation")
            counts = {key: rows.get(key, [n, 0, 0]) for key, n in truth.items()}
            yield key, label, *summarize(report({product: counts})["all"])


if __name__ == "__main__":
    [result] = load("context_holdout_results.txt")
    for record in audit(result):
        print(*record)
