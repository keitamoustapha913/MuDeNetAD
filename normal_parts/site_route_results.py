"""Audit the selector against the spatial baseline with matched per-photo records."""

from .block_extent_results import replay
from .extent_mass_results import read
from .five_product_audit import audit
from .site_route import candidate


def spatial(seed):
    old = read("block_joint")
    data = read("block_blend")
    prior = {
        k: {**d, "scores": {"all" + seed: data[k]["scores"]["mild" + seed]}}
        for k, d in old.items()
    }
    return replay({k: d["images"] for k, d in data.items()}, prior, "region", seed)


def select(base, discovery, fixed, moving, seed, *, review=True):
    if base.keys() != discovery.keys() or base.keys() != moving.keys():
        raise ValueError("Different product sets")
    selected = {}
    for name, rows in base.items():
        info = discovery[name][0]
        mode = candidate(
            info["separation"], info.get("validation", 0), info.get("stable", 0)
        )
        result = rows
        if mode == "stationary":
            valid, records = fixed[name]
            method = "mass" + seed
            count, n = valid[method]
            if count / n >= 0.95:
                result = {k: r[method] for k, r in records.items()}
        if mode == "mobile" and seed in moving[name]:
            result = {k: r[int(review)] for k, r in moving[name][seed].items()}
        if rows.keys() != result.keys() or any(
            v[0] != result[k][0] for k, v in rows.items()
        ):
            raise ValueError("Changed photos or annotations")
        selected[name] = result
    return selected


def current(seed):
    return select(
        spatial(seed), read("site_set"), read("site_chroma"), read("mobile_set"), seed
    )


def with_frame(rows, seed, contrast=False):
    result = rows.copy()
    for name, records in read("site_frame").items():
        if {k: r[seed][0] for k, r in records.items()} != rows[name]:
            raise ValueError("Different site-count baseline")
        result[name] = {k: r[seed][2 if contrast else 1] for k, r in records.items()}
    return result


if __name__ == "__main__":
    data = [read(m) for m in ["site_set", "site_chroma", "mobile_set"]]
    for s in ("42", "7"):
        old = spatial(s)
        for label, rows in [
            ("original", old),
            ("inventory", select(old, *data, s, review=False)),
            ("review", select(old, *data, s)),
            ("frame", with_frame(select(old, *data, s), s)),
        ]:
            print(s, label)
            for name, g, (score, m, miss, alarm, _) in audit(rows):
                if (
                    name == "all"
                    or g == "logical_anomalies"
                    or (name in data[1] or data[2][name])
                ):
                    print(name, g, round(score, 3), round(m, 3), miss, alarm)
