# Can the inspector distinguish a bent rim from a hidden one?

A neighboring metal part can hide the edge of a healthy washer. To study this, we taught two classifiers what a bend or a gap looks like by altering profiles of healthy parts. The inspector fits a circle to the visible edge and compares deviations with healthy examples. Before raising a new gap warning it also checks for bright material just beyond the apparent gap.

| Screw bag check | Structural Dice | Damaged photos with overlap out of 82 | Healthy alarms |
|---|---:|---:|---:|
| Previous patch comparison | 83.41 / 83.05% | 74 / 74 | 1 / 3 |
| Without checking outside the gap | 83.75 / 83.48% | 78 / 78 | 5 / 5 |
| With surrounding brightness check | 83.93 / 83.56% | 78 / 78 | 1 / 3 |

Pairs show seeds 42 and 7. Mean Dice per damaged photo rose from 70.78 / 70.29% to 74.72 / 73.90%. Logical results stayed unchanged. Photos 016, 033, 038 and 052 gained overlap in both runs. On 038 the inspector found 95 of 102 damaged pixels but marked 234 / 363 pixels overall. Oversized warnings remain a problem.

We reviewed benchmark failures during development. The surrounding brightness rule and distance range of 1.4 to 2.2 outer radii are manual choices. These retrospective results do not establish performance on unseen products.

## Reproduction

Set BAG to the extracted screw bag directory. Fresh fits reproduced the candidate records on 341 bags per seed. The other four products use their earlier predictions.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7
do
  python -B -m normal_parts.shared_flex_check "$BAG" "$seed" --verify
  python -B -m normal_parts.shared_flex_live "$BAG" "$seed"
done
python -B -m normal_parts.shared_flex_report
python -B -m unittest tests.test_shared_flex
```
