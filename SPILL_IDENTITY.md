# When should a small warning grow?

The [outline review](SPILL_OBJECT.md) could shrink a broad warning on breakfast box 024. It left a partial warning on 016 unchanged. Accepting every small expansion also enlarged a warning on 056 far beyond the damage.

We trained a small network to distinguish color distributions inside automatically located healthy components from versions with simulated color and contrast changes. The input contains five percentiles per color channel. For small expansions below the reference size interval, whole95 requires the proposed region to score above the 95th percentile of healthy validation crops. The previous large-object shrink rule stays in place. The checker scores proposals before loading annotations.

## Replaying the 275 breakfast boxes

Each column uses a different set of four saved outline models. Four separate appearance fits gave the same whole95 decisions in both groups. Only structural cases 016 and 024 changed relative to the [direct evaluation](SURFACE_JOINT.md).

| Rule | Breakfast structural Dice, first group | Second group |
|---|---:|---:|
| Shrink only | 91.08% | 91.05% |
| Allow every small expansion | 90.87% | 90.95% |
| Require unanimous pixels over half the union for expansion | 91.20% | 91.25% |
| Require unfamiliar appearance for expansion | 91.20% | 91.18% |

With whole95, five-product pooled structural Dice reached 89.73% and 89.72%. Mean structural Dice per damaged breakfast box reached 70.10% and 70.11%. All 15 physical misses remained. Simple agreement performed equally well or better. Removing the size checks at appearance seed 42 allowed a local replacement on logical case 047 and lost the correction on 024 in both groups. Appearance alone did not reliably decide when to replace a warning.

These are optional count replays on the same development photographs. The decision rules were informed by benchmark errors. The eight comparisons reuse the same data and cannot establish generalization.

## Reproduce from the saved outline masks

Run in the vision environment from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7 13 29
do
    python -B -m spill_identity_check .artifacts/cross/breakfast_box "$seed" | cmp - "spill_identity_$seed.txt" || exit 1
done
python -B -m spill_identity_report
python -B -m unittest tests.test_spill_identity
```
