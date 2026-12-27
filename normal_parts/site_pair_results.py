"""Audit continuous path prediction against earlier five-product outputs."""

from .extent_mass_results import read
from .site_fine_results import details, summarize
from .site_match_results import decisions
from .site_presence_results import combined
from .site_presence_results import current as prior


def current(seed):
    old, area = prior(seed)
    return combined(
        old,
        read("site_presence"),
        read("site_overlap"),
        read("site_mix"),
        read("site_set"),
        seed,
    ), area


def apply(old, data, seed, index, margin, *, both=True, replace=False):
    if old.keys() != data.keys():
        raise ValueError("Different collections")
    result = {}
    for name, r in data.items():
        updated = old[name].copy()
        if r and r["valid"] >= 0.9 * r["n"]:
            flags = [decisions(r, s, index) for s in (("42", "7") if both else (seed,))]
            if not r["images"].keys() == updated.keys() == flags[0].keys():
                raise ValueError("Different photos")
            for key, (t, _, p) in old[name].items():
                if (replace or not p) and all(f[key] for f in flags):
                    updated[key] = [
                        t,
                        *r["images"][key][
                            ("straight" if index == 5 else seed) + "_" + str(margin)
                        ],
                    ]
        result[name] = updated
    return result


if __name__ == "__main__":
    data = read("site_pair")
    for seed in ("42", "7"):
        old, _ = current(seed)
        print(seed, "prior", *summarize(old))
        for index in range(6):
            for both in (False, True):
                for margin in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
                    rows = apply(old, data, seed, index, margin, both=both)
                    print(seed, index, both, margin, *summarize(rows))
                    if index == 0 and both and margin == 1.5:
                        details(rows)
