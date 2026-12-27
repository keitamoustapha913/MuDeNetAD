"""Measure regional shortage alarms against the existing spatial composition stage."""

from .extent_mass_results import read
from .site_fine_results import details, summarize
from .site_mix_results import apply, spatial
from .site_mix_results import current as prior
from .site_route import candidate


def current(seed):
    old, area = prior(seed)
    return spatial(old, read("site_mix"), read("site_set")), area


def select(old, data, discovery, seed, index, margin, both=True):
    if old.keys() != discovery.keys():
        raise ValueError("Different collections")
    rows = apply(old, data, seed, index, margin, both)
    for name, (info, *_) in discovery.items():
        if (
            candidate(
                info["separation"], info.get("validation", 0), info.get("stable", 0)
            )
            != "spatial"
        ):
            rows[name] = old[name].copy()
    return rows


def subset(rows):
    return sum(
        int(rows["breakfast_box"][f"logical_anomalies/{i:03d}"][1] > 0)
        for i in range(3, 14)
    )


def combined(old, data, control, original, discovery, seed):
    rows = select(old, data, discovery, seed, 1, 4)
    if rows.keys() != original.keys():
        raise ValueError("Different collections")
    for name, r in original.items():
        if r["keys"] != data[name]["keys"] or r["n"] != data[name]["n"]:
            raise ValueError("Different photographs")
        for i, k in enumerate(r["keys"], r["n"]):
            if max(r["scores"][s][i][0] for s in ("42", "7")) <= 1:
                rows[name][k] = old[name][k]
    return select(rows, control, discovery, seed, 0, 1.5)


if __name__ == "__main__":
    data = read("site_presence")
    control = read("site_overlap")
    discovery = read("site_set")
    if data.keys() != control.keys() or any(
        r["sizes"] != control[k]["sizes"] or r["keys"] != control[k]["keys"]
        for k, r in data.items()
    ):
        raise ValueError("Region sizes or photo lists changed")
    for seed in ("42", "7"):
        old, _ = current(seed)
        print(seed, "prior", *summarize(old), subset(old))
        for margin in (1, 1.25, 1.5):
            rows = select(old, control, discovery, seed, 0, margin)
            print(seed, "control", margin, *summarize(rows), subset(rows))
        for index in range(4):
            for margin in (1, 1.5, 2, 4):
                rows = select(old, data, discovery, seed, index, margin)
                print(seed, index, margin, *summarize(rows), subset(rows))
                if index == 1 and margin == 2:
                    details(rows)

        rows = combined(old, data, control, read("site_mix"), discovery, seed)
        print(seed, "combined", *summarize(rows), subset(rows))
        details(rows)
