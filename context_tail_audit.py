"""Recount missing extensions after the confirmed fragment fallback."""

from context_completion_audit import audit as validate
from context_completion_audit import prior_records
from context_density_audit import summarize, supplement
from moving_evidence_audit import load
from normal_parts.live_evaluate import report


def audit(data):
    product, truth, runs = data
    [completion] = load("context_completion_results.txt")
    list(validate(completion))
    name, records = prior_records()
    if (
        name != product
        or truth != completion[3]
        or set(runs)
        != {f"{s}_{mode}" for s in (42, 7) for mode in ("shift", "remove", "shared")}
    ):
        raise ValueError("Unexpected coverage")
    for key, (_, variants) in runs.items():
        seed = key.split("_")[0]
        before = records[seed]
        changes = completion[-1][seed][2]
        prior = supplement(
            before, {p: changes.get(p, [n, 0, 0]) for p, n in truth.items()}
        )
        if not variants[2].keys() <= variants[1].keys():
            raise ValueError("Visibility introduced extra warnings")
        for label, alerts in zip(("plain", "dark", "visible"), variants, strict=True):
            if not alerts.keys() <= truth.keys() or any(
                v[0] != truth[k] for k, v in alerts.items()
            ):
                raise ValueError("Unexpected annotation")
            rows = supplement(
                prior, {p: alerts.get(p, [n, 0, 0]) for p, n in truth.items()}
            )
            yield key, label, *summarize(report({product: rows})["all"])


if __name__ == "__main__":
    for row in audit(load("context_tail_results.txt")[0]):
        print(*row)
