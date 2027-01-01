# Can the inspector recognize an unfamiliar size?

A large metal object can have the same colors as ordinary parts. After the [color and enclosure review](SHARED_INTRUSION.md), one missed object alone accounted for 9,439 annotated pixels. We tested whether learning to distinguish original and resized healthy photographs would expose changes in local appearance.

## What the network learns

Each training photo provides examples at its original size and at one of three artificial scales (0.55, 1.8 or 2.4). A small neural classifier compares local brightness, color differences and texture measurements from three neighborhood sizes. It learns to predict whether the sample was rescaled. The classifier sees neither product names nor defect annotations. It can exploit interpolation artifacts, so this test does not establish that it understands individual objects.

We compared the strongest response anywhere on healthy validation images with the strongest response near each location. The local comparison often flagged ordinary changes in position. We then required the warning to persist when smoothed over a larger area. The middle mask must cover three to ten 52 × 52 pixel windows. The broader mask must cover one to two times that area and exceed its local reference by more than 1.5 classifier score units. These checks compare areas only. They cannot establish that the masks describe the same object.

The optional ScaleReview applies the check only when the previous prediction is empty and the earlier enclosure detector qualified on healthy images. Only screw bags qualified. We chose the restrictions after examining benchmark failures and scores. The default inspector stays unchanged.

## Comparison on the same 1,568 photographs

Pairs give seeds 42 and 7. All variants preserve existing warnings. The first two controls add any new warning at the middle smoothing scale.

| Method | Healthy alarms out of 575 | Structural Dice across all five | Damaged photos with any overlap out of 432 |
|---|---:|---:|---:|
| Previous inspector | 12 / 19 | 76.91 / 76.42% | 286 / 280 |
| Global reference | 34 / 38 | 76.57 / 76.20% | 288 / 282 |
| Local reference | 398 / 411 | 16.78 / 16.17% | 319 / 315 |
| Local with size checks on all products | 19 / 20 | 75.51 / 76.31% | 287 / 281 |
| Local with size and enclosure checks | 12 / 19 | 77.02 / 76.57% | 287 / 281 |

The selected variant changes only screw bag structural photo 075. It covers 8,237 / 7,671 true pixels and predicts 14,440 / 10,501 pixels. Screw bag pooled structural Dice rises from 45.79 / 49.11% to 49.95 / 53.42%. Mean Dice per damaged bag rises from 39.59 / 39.52% to 40.44 / 40.46%. In both runs the gain disappears if we exclude this one photograph.

Across all five products logical Dice remains 85.42 / 85.47%, combined Dice reaches 84.71 / 84.69% and 11 of 15 pooled targets pass. The model still misses 35 / 36 damaged bags completely. The unrestricted results argue against extending this rule to every product. The next experiment should compare components with normal examples at their observed poses, so movement alone is less likely to trigger an alarm.

## Reproduction

Use the repository vision environment. The first loop evaluates the scale classifier on all products independently of the earlier inspector. The report combines those counts with the earlier archive. The live check refits the changed route and compares predicted area, annotated area and overlap per photo.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for seed in 42 7; do
    for root in "${roots[@]}"; do
        python -B -m normal_parts.shared_density_check "$root" "$seed" | gzip -9n | base64 > "shared_density_${root##*/}_$seed.txt"
    done
    python -B -m normal_parts.shared_density_live "${roots[2]}" "$seed"
done
python -B -m normal_parts.shared_density_report
python -B -m unittest tests.test_shared_density
```
