"""Measure subtle edits with frozen alarms and with the retrained decoder's scores."""

from statistics import mean

from .block_extent_results import replay, report
from .extent_mass_results import read


def review(data, prior, method, seed, *, refresh=False, alarm=None):
    outlines = {name: r["images"] for name, r in data.items()}
    if refresh or alarm:
        # Use the raw network for the alarm. Adjusted validation scores include
        # their own responses in the normal spatial reference.
        model = (alarm or method.removeprefix("low").removeprefix("adj")) + seed
        if model not in ("region" + seed, "mild" + seed):
            raise ValueError("Alarm requires raw network scores")
        prior = {
            k: {**d, "scores": {"all" + seed: data[k]["scores"][model]}}
            for k, d in prior.items()
        }
    rows = replay(outlines, prior, method, seed)
    means, totals = report(rows)
    healthy = sum(
        v[2] for d in rows.values() for k, v in d.items() if k.startswith("good/")
    )
    return means, totals, healthy


if __name__ == "__main__":
    data = read("block_blend")
    prior = read("block_joint")
    for refresh in (False, True):
        print(
            "new alarm" if refresh else "fixed alarm",
            "mean logical, pooled L S C, misses, alarms, healthy pixels",
        )
        for s in ("42", "7"):
            for method in (
                "region",
                "mild",
                "adjregion",
                "adjmild",
                "lowregion",
                "lowmild",
                "lowadjregion",
                "lowadjmild",
            ):
                means, totals, pixels = review(data, prior, method, s, refresh=refresh)
                print(
                    method + s,
                    round(mean(means.values()), 2),
                    *[round(v[0], 2) for v in totals.values()],
                    *totals["logical_anomalies"][2:4],
                    pixels,
                )

    for s in ("42", "7"):
        means, totals, pixels = review(data, prior, "region", s, alarm="mild")
        print(
            "Mild alarm with region outline",
            s,
            mean(means.values()),
            means,
            totals,
            pixels,
        )
