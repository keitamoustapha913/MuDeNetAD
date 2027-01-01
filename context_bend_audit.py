"""Measure additional coverage of the partial rotation classifier."""

from context_completion_audit import prior_records
from context_density_audit import summarize, supplement
from context_tail_audit import audit as validate
from moving_evidence_audit import load
from normal_parts.live_evaluate import report


def audit(data, joint=False):
    product, truth, runs = data
    [tail] = load("context_tail_results.txt")
    list(validate(tail))
    [completion] = load("context_completion_results.txt")
    name, records = prior_records()
    if name != product or truth != tail[1] or set(runs) != {"42", "7"}:
        raise ValueError("Unexpected coverage")
    for seed, (_, variants) in runs.items():
        changes = tail[-1][seed + "_remove"][1][2] | completion[-1][seed][2]
        before = supplement(
            records[seed], {k: changes.get(k, [n, 0, 0]) for k, n in truth.items()}
        )
        labels = ("consensus",) if joint else ("observed", "both")
        if joint:
            for index, mode in enumerate(("bend", "ridge")):
                limit, proposals = load(f"context_{mode}_results.txt")[0][2][seed]
                if (
                    limit != runs[seed][0][index]
                    or not variants[0].keys() <= proposals[1].keys()
                ):
                    raise ValueError("Inconsistent component agreement")
        for label, alerts in zip(labels, variants, strict=True):
            if not alerts.keys() <= truth.keys():
                raise ValueError("Unexpected photograph")
            rows = supplement(
                before, {k: alerts.get(k, [n, 0, 0]) for k, n in truth.items()}
            )
            yield seed, label, *summarize(report({product: rows})["all"])


if __name__ == "__main__":
    for mode in ("bend", "ridge", "bend_joint"):
        for row in audit(load(f"context_{mode}_results.txt")[0], mode == "bend_joint"):
            print(mode, *row)
