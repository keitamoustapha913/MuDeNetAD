# Which part of a compartment changed?

The [direct inspector](SHARED_LIVE.md) marked the same 81,984 pixels for several very different problems. On breakfast box 045 this included 10,687 correct pixels for a 10,735-pixel defect. Other examples had the opposite problem. Logical boxes 055, 064 and 066 had no warning despite a combined 254,839 annotated pixels.

## What the network learns

The [patch classifier](normal_parts/shared_origin.py) uses the regions already discovered by the [material model](SHARED_PRESENCE.md). Each healthy patch gets a label from its location, with a separate class for the surroundings. The network predicts that label from color and texture at two scales. Its inputs exclude coordinates. We sample every third training photo and train for 800 steps. A control permutes the spatial labels before training.

An unexpected patch gets a score of one minus the probability assigned to its usual region. Alternating healthy validation images estimate each position's mean and standard deviation with a floor of 0.05. We average standardized scores over five by five patches. The remaining healthy images set the maximum permitted peak in each region.

We retain connected patches above two standardized units if they contain a peak above the region's healthy limit. This mask can replace a larger existing warning when the original region appearance check fired. A shortage of an expected ingredient still gets the entire region. These rules select complete masks and do not require spatial containment. Finally, if no warning remains, we apply the earlier [hue range check](SITE_MATERIAL_PRESENCE.md) to the current learned regions. It looks for color ranges normally occupying at least 2% of the region that fall below half their smallest healthy fraction.

## Results on breakfast boxes

All results are percentages at seeds 42 / 7 except for overlap counts. The same 275 photos were used twice.

| Review | Logical Dice | Mean logical Dice | Logical hits / 83 | Structural Dice | Combined Dice |
|---|---:|---:|---:|---:|---:|
| Previous | 75.70 / 76.22 | 67.59 / 68.10 | 75 / 75 | 51.12 / 52.19 | 69.03 / 69.76 |
| Trim with shuffled spatial labels | 75.70 / 76.22 | 67.59 / 68.10 | 75 / 75 | 51.12 / 52.19 | 69.03 / 69.76 |
| Trim any warning | 79.53 / 79.25 | 71.38 / 70.56 | 76 / 76 | 52.86 / 52.17 | 73.53 / 72.96 |
| Preserve shortages | 80.29 / 79.11 | 72.39 / 70.61 | 75 / 75 | 52.86 / 52.17 | 74.21 / 72.91 |
| Also check missing colors | 81.33 / 80.19 | 75.28 / 73.55 | 78 / 78 | 52.86 / 52.17 | 75.09 / 73.82 |

Each selected run flagged one healthy box. In the first run, the new mask on 045 covered 10,320 pixels, including 6,937 correct pixels. Precision improved at a cost to recall. The number of physical defects with overlap fell from 35 to 33 at seed 42 and stayed at 34 at seed 7.

A separate landmark network discovered three recurring centers in one region on all 62 healthy validation images. Replacing the warning with that region on count changes lowered logical Dice to 73.86 / 78.66 and flagged a second healthy box. Even using this only on empty predictions failed to add a logical hit. We excluded this network from the selected review. The three large misses remain unresolved.

## Five-product comparison

Only boxes qualified for this check. The new inspector uses the review by default. The [original runner](normal_parts/shared_live_check.py) explicitly disables it to reproduce the earlier baseline. The [new report](normal_parts/shared_origin_report.py) uses the previous direct predictions for the four unchanged products. We refit the patch classifiers twice and compared their saved proposal counts. An additional [single-photo run](normal_parts/shared_origin_live.py) checks the selected configuration without the controls. Counts do not establish bitwise mask identity.

| Metric | Before | After |
|---|---:|---:|
| Pooled logical Dice | 83.96 / 84.12 | 85.43 / 85.21 |
| Mean logical Dice | 68.80 / 68.83 | 69.93 / 69.64 |
| Pooled structural Dice | 48.16 / 48.78 | 48.38 / 48.03 |
| Pooled combined Dice | 79.45 / 79.65 | 81.55 / 81.19 |
| Logical overlaps / 561 | 476 / 479 | 479 / 482 |
| Healthy alarms / 575 | 6 / 9 | 6 / 9 |

Both runs passed 10 of 15 product-level targets. Logical Dice exceeded 80% for all five. Breakfast boxes remained below 80% combined Dice. Only bottles passed the structural target. This is a retrospective result with manually chosen decision rules, distinct fitted models and no blind transfer test.

## Reproduction

Run in the vision environment.

```bash
set -o pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for seed in 42 7
do
    python -B -m normal_parts.shared_origin_check "$seed" "${roots[@]}" | gzip -9n | base64 | cmp - "shared_origin_$seed.txt" || exit 1
    python -B -m normal_parts.shared_origin_live "$seed" "${roots[@]}" || exit 1
done
python -B -m normal_parts.shared_origin_report
python -B -m unittest tests.test_shared_origin tests.test_shared_live
```
