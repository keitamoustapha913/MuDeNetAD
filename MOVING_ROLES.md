# Can the network learn which objects normally travel together?

A bag can contain the right number of objects and still contain two of one kind when we expect one of each. Fixed image regions struggle because the pieces move. We tested whether real groups of objects teach the network more than randomly assembled groups.

We ran the same [eligibility check](moving_roles_check.py) on healthy images from all five products. Only screw bags qualified. The existing proposal method found enough remaining parts in 359 of 360 training bags. We aligned and pooled their images and averaged vertical reflections. The [network](moving_balance.py) can assign parts to eight possible groups. Training favors differences within a photograph and consistent totals across photographs. The most common inventory must contain multiple groups and occur in over half the training examples.

All four runs learned one of each of two groups in 354 or 355 examples. Shuffling the groups of objects across photos before training reduced agreement to 167–191 examples. We only review empty mobile predictions. When familiar parts have unexpected counts, the weakest classification margin must exceed the highest such margin on healthy validation images. The [outline rule](moving_modes.py) still uses engineered geometry.

## Screw bag results

These rows use the mobile detector alone on bags. Overlap means at least one correct pixel on a logical defect. There were 137 logical defects and 122 healthy bags.

| Training | Pooled logical Dice | Mean logical Dice per photo | Overlap | Healthy alarms |
|---|---:|---:|---:|---:|
| Before review | 83.90% | 35.31% | 52 | 0 |
| Seed 42 | 84.20% | 50.33% | 89 | 1 |
| Seed 7 | 84.25% | 51.53% | 92 | 1 |
| Seed 13 with base 42 | 84.29% | 57.30% | 106 | 2 |
| Seed 29 with base 42 | 84.23% | 50.99% | 90 | 1 |

The shuffled versions reached 52, 52, 52 and 56 overlaps respectively. The earlier explicit two-role comparison reached 89 and 90 overlaps with zero healthy alarms at seeds 42 and 7. Learning the inventory relaxed an assumption without consistently beating that comparison.

## Across five products

We replayed [fixed-region counts](SHARED_PAIRS.md) on the other four products. Using mobile predictions exclusively where eligible raised five-product pooled logical Dice from 49.41% to 49.58% and from 49.84% to 50.01% relative to mobile without the extra review. Structural Dice remained low at 7.36% and 12.46%. Combined Dice reached 41.16% and 43.76%. This is an experimental count replay, separate from the hybrid benchmark. The benchmark informed development. Generalization remains untested.

## Reproduction

Run in the vision environment from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for i in 0 1 2 3 4
do
    python -B -m moving_roles_check "${roots[i]}" | cmp - "moving_roles_$i.txt" || exit 1
done
python -B -m moving_roles_report
python -B -m unittest tests.test_moving_roles
```
