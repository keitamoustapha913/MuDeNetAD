"""Measure fixed-outline recovery for contiguous patch alarms."""

from .extent_mass_results import read
from .site_match_results import apply, baseline, report


def ceiling(rows):
    """Diagnostic upper bound with truth available to accept/reject each outline."""
    truth = sum(t for t, _, _ in rows)
    if truth <= 0 or any(min(t, h, p) < 0 or h > min(t, p) for t, h, p in rows):
        raise ValueError("Invalid outline counts")
    # At Dice d, including another outline helps exactly when 2h/p > d.
    # An optimum is therefore a prefix ordered by decreasing precision.
    hit = pred = 0
    best = 0.0
    for h, p in sorted(
        ((h, p) for _, h, p in rows if p),
        key=lambda pair: pair[0] / pair[1],
        reverse=True,
    ):
        hit += h
        pred += p
        best = max(best, 200 * hit / (truth + pred))
    return best


def bounds(proposals, discovery, seed):
    for name, rows in baseline(seed).items():
        if discovery[name][0]["separation"] > 1:
            continue
        for group in ("logical_anomalies", "structural_anomalies"):
            candidates = []
            for key, (t, h, p) in rows.items():
                if key.split("/")[0] != group:
                    continue
                outline = proposals[name]["images"][key]["region" + seed]
                if p and list(outline) != [h, p]:
                    raise ValueError("Expected fixed outlines")
                candidates.append((t, *outline))
            yield name, group, ceiling(candidates)


if __name__ == "__main__":
    data = [read(m) for m in ("block_blend", "site_set", "site_scale")]
    for seed in ("42", "7"):
        old = baseline(seed)
        for method in (
            "rawlocal",
            "postlocal",
            "postcondition",
            "postgap",
            "raw" + seed,
            "post" + seed,
            "pre" + seed,
        ):
            for i, size in enumerate((1, 3, 5)):
                rows = apply(old, *data, seed, method, i)
                summary, _ = report(rows)
                print(
                    seed,
                    method,
                    size,
                    *summary["logical_anomalies"],
                    *summary["structural_anomalies"][:3],
                    summary["combined"][0],
                )
    for seed in ("42", "7"):
        for name, group, limit in bounds(*data[:2], seed):
            print(seed, "ceiling", name, group, round(limit, 2))
