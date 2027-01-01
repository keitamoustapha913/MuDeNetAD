"""Recount replacement and fallback decisions after orientation learning."""

from context_density_audit import summarize, supplement
from context_glare_audit import prior
from moving_evidence_audit import load
from normal_parts.live_evaluate import report


def previous(seed):
    product, base = prior(seed)
    [bright] = [r for r in load("context_glare_all_results.txt") if r[0] == product]
    alerts = bright[2]["0"][0]
    return product, base | alerts


def audit(data):
    product, seed, counts, limits, variants = data
    name, before = previous(str(seed))
    if name != product or len(counts) != 3 or len(limits) != 2:
        raise ValueError("Unexpected run")
    yield seed, "before", "original", *summarize(report({product: before})["all"])
    raw, high, both, near = variants
    if not both.keys() <= raw.keys() & high.keys() or not near.keys() <= both.keys():
        raise ValueError("Inconsistent agreement")
    for label, alerts in zip(("raw", "high", "both", "near"), variants, strict=True):
        if not alerts.keys() <= before.keys() or any(
            v[0] != before[k][0] or not 0 <= v[1] <= min(v[0], v[2])
            for k, v in alerts.items()
        ):
            raise ValueError("Inconsistent proposal")
        rows = {k: alerts.get(k, [n, 0, 0]) for k, (n, _, _) in before.items()}
        for policy, first, second in [
            ("fallback", before, rows),
            ("priority", rows, before),
        ]:
            yield (
                seed,
                label,
                policy,
                *summarize(report({name: supplement(first, second)})["all"]),
            )


if __name__ == "__main__":
    for seed in (42, 7):
        for row in audit(load(f"context_direction_{seed}.txt")[0]):
            print(*row)
