# Can an independent warning correct a misplaced one?

The [patch context experiment](PATCH_CONTEXT.md) recovered a missed bottle defect but reduced accuracy on two other photographs. It replaced every nonempty warning when two neural networks supported a larger alternative. When the two masks already point to the same part, the larger one may simply add background.

The [new comparison](context_disagreement.py) requires a complete spatial disagreement between the original and the verified larger mask. It compares replacing the original with keeping both regions. A separate control retains the original size-only rule. These are engineered decisions motivated by previous benchmark failures. The network scores and the 95th percentile validation cutoff are unchanged.

The [evaluation](context_disagreement_check.py) refit both patch networks on normal images and inspected the original seed 42 masks for all 1,568 photographs. It verified the larger alternatives against the earlier experiment and required the original counts to match the paired checkpoint. The [audit](context_disagreement_audit.py) also checks that a disjoint union has exactly the sum of the two areas and overlaps.

## Results before inventory and boundary review

Only three photographs qualified for size-based replacement. The [recorded alternatives](context_disagreement_results.txt) show the original and new warnings intersecting on breakfast box 002 and pushpin tray 040. Both original masks stayed intact under the new rule. On bottle 049, the original 561 marked pixels missed the damage completely. The second mask covered 1,014 of 1,533 defective pixels with 1,040 predicted pixels. Replacing the warning raised Dice from zero to 78.82%. Keeping both regions gave 64.71%.

| Rule | Pooled structural Dice | Mean structural Dice per photo | Physical photos with overlap | Improvements / declines |
|---|---:|---:|---:|---:|
| Original | 88.579 | 74.923 | 414 / 432 | 0 / 0 |
| Larger verified mask | 88.609 | 75.077 | 415 / 432 | 1 / 2 |
| Replace only on complete disagreement | 88.612 | 75.105 | 415 / 432 | 1 / 0 |
| Keep both on complete disagreement | 88.602 | 75.073 | 415 / 432 | 1 / 0 |

All 15 pooled targets held and all 575 healthy photos stayed clear. The alternative cannot recover an empty prediction. This single corrected case is retrospective evidence. The decision rule was prompted by these same examples, and a second run on the same photographs cannot establish that it generalizes. The [joint inspector](JOINT_INSPECTOR.md) remains unchanged.

## Reproduction

Use the ordered [product roots](LIVE_INVENTORY.md) and [verified masks](BOUNDARY_AFFINITY.md#reproduction).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m context_disagreement_check "${roots[@]}" .artifacts/five/completion-42-{0,1,3,4,2}.xz | cmp - context_disagreement_results.txt
python -B -m context_disagreement_audit context_disagreement_results.txt
python -B -m unittest tests.test_context_disagreement tests.test_patch_context tests.test_joint_inspector
```

The [fresh check](context_disagreement_live.py) accepts a paired checkpoint, seed, root index and all five roots. It fits the upstream inspector again and verifies the starting counts for every photograph. Its output records the changed masks for the complete-disagreement rule alone.

```bash
python -B -m context_disagreement_live .artifacts/five/live-both-7 7 0 "${roots[@]}"
```

## Replication on seed 7 starting predictions

The [fresh fits](context_replication_fresh.txt) cover bottles, breakfast boxes and screw bags, a total of 946 photographs. The [archived-mask comparison](context_replication_archived.txt) covers the other 622 photographs of pushpins and connectors. Both paths refit the patch networks on healthy photos. The [combined audit](context_replication.py) verifies the archived alternatives and selects only disjoint replacements. It checks all five collections against the seed 7 baseline.

Only bottle 049 changed. Its replacement again covered 1,014 of 1,533 annotated pixels with 26 extra pixels. Structural overlap increased from 413 to 414 of 432 damaged products. Pooled structural Dice rose from 88.600% to 88.634% and mean structural Dice from 74.786% to 74.968%. All 561 logical cases retained correct overlap and all 575 healthy predictions stayed clear. The 15 pooled thresholds still passed.

This comparison starts before inventory and boundary review. It does not show the effect of applying the same rule to the outputs of the [independently fitted joint inspector](JOINT_INSPECTOR.md#fresh-seed-7-evaluation). The same known case accounts for the benefit at both seeds.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for i in 0 1 2
do
    python -B -m context_disagreement_live .artifacts/five/live-both-7 7 "$i" "${roots[@]}"
done | cmp - context_replication_fresh.txt
python -B -m context_disagreement_check "${roots[@]}" .artifacts/five/completion-7-{3,4}.xz | cmp - context_replication_archived.txt
python -B -m context_replication context_replication_fresh.txt context_replication_archived.txt
python -B -m unittest tests.test_context_replication tests.test_context_disagreement tests.test_joint_inspector
```
