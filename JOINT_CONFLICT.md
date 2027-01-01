# Does a second opinion still help after inventory and boundary review?

The [disagreement check](CONTEXT_DISAGREEMENT.md) replaced a misplaced bottle warning with a larger, separately verified region. Inventory review can change the initial warning's area. Boundary correction can remove the last overlapping pixels between two regions. These changes could affect which masks qualify for replacement.

We [evaluate three orders](joint_conflict.py) with the same input image and verified seed 42 starting mask on each photograph.

- **Joint** applies inventory review and the boundary network.
- **First** applies the disagreement check to the starting mask, then runs the inventory and boundary stages on the result.
- **Last** runs the joint inspector, then checks whether the context proposal conflicts with its final mask.

When two inputs are pixel-identical, the comparison reuses the result of that stage. Each option uses the same inventory and context fits. Only the boundary fit changes between the two runs. The [audit](joint_conflict_audit.py) checks the original masks' counts in the archive reader, the two standalone reviews against earlier measurements, and each product's joint totals and means against the [previous study](BOUNDARY_JOINT.md). It rejects any change in alarm presence. A separate [per-photo comparison](joint_conflict_effects.py) records whether each Dice score rose or fell in both fits relative to the original inspector. A change at just one seed and changes in opposite directions both count as mixed.

## Reproduction

Use the ordered [product roots](LIVE_INVENTORY.md) and [verified masks](BOUNDARY_AFFINITY.md#reproduction).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m joint_conflict "${roots[@]}" .artifacts/five/completion-42-{0,1,3,4,2}.xz > .artifacts/five/joint-conflict.txt
python -B -m joint_conflict_audit .artifacts/five/joint-conflict.txt | cmp - joint_conflict_results.txt
python -B -m joint_conflict_effects .artifacts/five/joint-conflict.txt | cmp - joint_conflict_effects.txt
python -B -m unittest tests.test_joint_conflict tests.test_context_disagreement tests.test_joint_inspector tests.test_boundary_joint tests.test_boundary_joint_report
```

## Results across 1,568 photographs

Both orders produced identical per-photo pixel counts at each boundary seed. Only bottle 049 changed relative to the joint inspector. Its original 561 highlighted pixels missed the damage entirely. The replacement covered 1,014 of 1,533 damaged pixels with 26 extra pixels, giving 78.82% Dice. The [size comparison](CONFLICT_SIZE.md) explains why we retained the larger-region requirement.

| Boundary seed | Pooled logical | Pooled structural before → after | Mean structural before → after | Pooled combined after |
|---|---:|---:|---:|---:|
| 42 | 94.05% | 88.63% → 88.66% | 74.96% → 75.15% | 93.51% |
| 7 | 94.10% | 88.67% → 88.70% | 75.02% → 75.20% | 93.56% |

All 15 targets passed in every configuration. Both orders touched the defect on 561 of 561 logical cases and 415 of 432 damaged products. The 575 healthy photographs stayed clear. The improvement depends on a single case in a retrospective benchmark. Both boundary fits share the same starting predictions. See the [counts](joint_conflict_results.txt) and [per-product gains and losses](joint_conflict_effects.txt).
