"""Recount additions and replacements using the prior inspector's selected checks."""

from context_absence_audit import summary
from context_complete_cells_audit import audit as validate
from moving_evidence_audit import load


def merge(rows, alerts, policy):
    if not alerts.keys() <= rows.keys() or any(
        v[0] != rows[k][1][0] or not 0 <= v[1] <= min(v[0], v[2])
        for k, v in alerts.items()
    ):
        raise ValueError("Different photographs")
    allowed = {
        "empty": {"clear"},
        "direction": {"clear", "direction"},
        "priority": {route for route, _ in rows.values()},
    }[policy]
    return {
        k: alerts.get(k, v) if route in allowed else v for k, (route, v) in rows.items()
    }


def audit():
    list(validate())
    for seed in (42, 7, 13, 29):
        [name, primary, _, prior] = load(f"context_complete_cells_{seed}.txt")[0]
        product, s, runs = load(f"context_chip_{seed}.txt")[0]
        if (
            product != name
            or seed != s
            or seed != primary
            or set(runs) != {"fixed", "recenter"}
        ):
            raise ValueError("Unexpected run")
        for mode, (_, variants) in runs.items():
            for level, alerts in zip((0.35, 0.65), variants, strict=True):
                for policy in ("empty", "direction", "priority"):
                    yield (
                        seed,
                        mode,
                        level,
                        policy,
                        *summary({name: merge(prior, alerts, policy)}),
                    )


if __name__ == "__main__":
    for row in audit():
        print(*row)
