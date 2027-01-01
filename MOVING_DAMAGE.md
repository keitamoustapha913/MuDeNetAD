# Distinguishing a damaged part from a missing one

The [local flow review](SHARED_LOCAL_FLOW.md) preserved every existing warning. Three damaged bags still triggered outlines of the entire enclosure, totaling 419,098 predicted pixels for 2,053 actual defective pixels. A trace of the [inventory detector](moving_inspector.py) at seed 42 showed a group mismatch on all three. Two also had too few strong candidates. In photo 032 the detector had enough strong candidates, so improving the count alone could not fix every case.

## Learn a separate damage prediction

The [review network](moving_damage.py) trains on healthy images. The mobile detector supplies high-ranked examples of recurring parts and lower-ranked candidates as background examples. We simulate partial erasure, filling a central region and darkening. The network predicts which of three groups a crop belongs to and which pixels changed. The groups are intact candidates, background candidates and synthetic damage. Each prediction averages four rotations. We project the predicted outline back onto the photograph.

We repeated mobile eligibility on all five collections. Only screw bags qualified. The healthy fit found four recurring objects with a 69-pixel crop. Input names do not drive selection. The network learned to rank examples and predict outlines. The edits and decisions below are engineered and were chosen after looking at benchmark results.

* For a prior mask larger than the total area of the expected crops, require a candidate outside the counted set whose damage score beats both alternatives. Use the predicted mask above 0.5. This recovers two weak candidates that were left out.
* Otherwise, for a broad warning, check for a concentrated appearance change. If the raw flow region at 20% of its peak exceeds a quarter crop, take its half-peak outline. This separate rule handles photo 074, where the candidate network failed.
* For smaller or empty predictions, require a damage margin above the healthy validation maximum. Use the predicted mask above 0.8.

Replacing every warning above the healthy margin with a half-probability outline reduced logical Dice to 81.95% at seed 7. Two correct broad warnings shrank. The selected rule preserved pixel counts on every logically defective photo at both seeds. More alarms on healthy photos still cost a small amount of pooled logical Dice.

## Screw bag results

Pairs show seeds 42 / 7. A hit means at least one pixel inside the actual defect. There were 82 physically damaged and 122 healthy bags.

| Measure | Previous local flow | With damage review |
|---|---:|---:|
| Logical Dice % | 84.18 / 84.24 | 84.18 / 84.23 |
| Structural Dice % | 3.70 / 6.72 | 14.21 / 24.39 |
| Mean structural Dice % | 8.72 / 7.02 | 16.37 / 16.10 |
| Combined Dice % | 80.56 / 80.77 | 83.19 / 83.41 |
| Physical hits | 19 / 15 | 26 / 24 |
| Healthy alarms | 3 / 3 | 4 / 6 |

The three enclosure errors now cover 4,488 / 3,938 predicted pixels. The two runs differ substantially on larger defects. Photo 061 alone accounts for 8,289 of the 9,493 additional correct structural pixels at seed 7. The next limitation is recognizing surface damage on mobile objects even when the inventory looks normal. More than two thirds of damaged bags still have zero overlap.

Across all five products the optional review reaches pooled logical Dice of 85.42 / 85.21%, structural Dice of 60.69 / 59.55% and combined Dice of 82.82 / 82.38%. Ten of fifteen product targets pass. The four ineligible collections reuse unchanged local flow counts. This retrospective comparison does not establish generalization.

## Reproduction

Run in the vision environment from the repository root. The first two commands regenerate count archives. The live check refits the full eligible route including the shared inspector and local flow, then compares per-photo counts. For inference use DamageReview.learn(train, valid, seed) with the same healthy arrays as the [live inspector](SHARED_LIVE.md).

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m moving_damage_check .artifacts/cross/screw_bag | gzip -9n | base64 > moving_damage_bag.txt
python -B -m moving_damage_check ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/five/{pushpins,splicing_connectors} | gzip -9n | base64 > moving_damage_other.txt
python -B -m moving_damage_report
for seed in 42 7; do
    python -B -m moving_damage_live .artifacts/cross/screw_bag "$seed"
done
python -B -m unittest tests.test_moving_damage
```
