"""Recount missing spans only where the earlier model abstained."""

from .extent_mass_results import read
from .five_product_audit import audit
from .site_fine_results import summarize
from .site_pair_results import apply as pair
from .site_pair_results import current as prior


def current(seed):
    rows, areas = prior(seed)
    return pair(rows, read("site_pair"), seed, 4, 2.0), areas


def apply(rows, data, method):
    if data.keys() != rows.keys():
        raise ValueError("Different products")
    out = {}
    for name, old in rows.items():
        updated = old.copy()
        if data[name]:
            photos = data[name][method]["photos"]
            if photos.keys() != old.keys():
                raise ValueError("Different photos")
            for k, entry in photos.items():
                if entry and not old[k][2]:
                    updated[k] = [old[k][0], *entry[1:]]
        out[name] = updated
    return out


if __name__ == "__main__":
    data = read("site_gap")
    for seed in ("42", "7"):
        old, _ = current(seed)
        print(seed, "simple", summarize(apply(old, read("site_gap_simple"), seed)))
        for method in (None, seed, "control"):
            rows = apply(old, data, method) if method else old
            print(seed, method, summarize(rows))
            for n, g, (score, mean, miss, alarm, _) in audit(rows):
                if data.get(n):
                    print(n, g, round(score, 3), round(mean, 3), miss, alarm)
