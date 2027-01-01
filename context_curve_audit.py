"""Measure compact outlines on single-model and agreed bend proposals."""

from context_density_audit import summarize, supplement
from context_direction_audit import previous
from moving_evidence_audit import load
from normal_parts.live_evaluate import report


def add(seed, label, alerts):
    product, before = previous(seed)
    if not alerts.keys() <= before.keys() or any(
        v[0] != before[k][0] for k, v in alerts.items()
    ):
        raise ValueError("Different photographs")
    extra = {k: alerts.get(k, [n, 0, 0]) for k, (n, _, _) in before.items()}
    updated = supplement(before, extra)
    return seed, label, *summarize(report({product: updated})["all"])


def audit():
    [tail] = load("context_direction_tail.txt")
    for seed, other in [("42", "7"), ("7", "42")]:
        [original] = load(f"context_direction_{seed}.txt")
        [curve] = load(f"context_curve_{seed}.txt")
        [second] = load(f"context_direction_{other}.txt")
        if original[:4] != curve[:4] or curve[0] != tail[0] or curve[1] != int(seed):
            raise ValueError("Different training results")
        for label, results in zip(
            ("plain", "dark", "visible"), tail[2][seed][2], strict=True
        ):
            yield add(seed, "tail_" + label, results)
        for i, (label, results) in enumerate(
            zip(
                ("observed", "union", "joint_observed", "joint_union"),
                curve[-1],
                strict=True,
            )
        ):
            if not results.keys() <= original[-1][2 if i >= 2 else 0].keys():
                raise ValueError("Additional warning")
            yield add(seed, label, results)
            shared = {k: v for k, v in results.items() if k in second[-1][0]}
            yield add(seed, "repeat_" + label, shared)
            if label == "union":
                agreed = {
                    k: v
                    for k, v in tail[2][seed][2][-1].items()
                    if k in tail[2][other][2][-1]
                }
                yield add(seed, "repeat_tail_first", shared | agreed)
                yield add(seed, "repeat_curve_first", agreed | shared)


if __name__ == "__main__":
    for row in audit():
        print(*row)
