# Can the inspector learn what is missing when parts move freely?

The [fixed position experiment](SHARED_DENSE_OBJECTS.md) learned where pushpins belong. Loose parts can move across a bag, so there is no single place to look for a missing piece. The earlier regional color check found part of just **zero and one of 137 logical screw bag defects**.

We tested whether a network could learn inventory mistakes from healthy sets. The new [classifier](normal_parts/shared_dense_mobile.py) found **51 and 50 logical defects** with no additional healthy test alarms. The tradeoff was severe. On some damaged bags it marked most of the empty space as abnormal, lowering structural Dice. This is a separate experiment. It does not change the main inspector.

## How the training examples work

1. Refit the [occurrence detector](SHARED_OCCURRENCES.md) on the first 96 healthy photos of each product. A candidate count must recur in at least 80% of both training and healthy validation photos. Only screw bags qualified. The detector proposed four compact parts. Long parts remain outside this inventory.
2. Refit the [identity network](SHARED_PART_MIX.md) to reward visually distinct groups with consistent totals. It learned two of each kind in all 96 training bags and 58 / 59 of 60 validation bags. Neither the number four nor the names of the parts were supplied.
3. For each training bag, remove a detection, duplicate one or replace its predicted identity with another identity present in the bag. Repeat at each rank. Removing a part promotes the next background candidate. Identity replacement leaves detector scores unchanged. These are edits to features, not rendered images.
4. Train a small neural classifier to distinguish intact sets and the three edits. It receives summed identity probabilities and two measurements at the expected count and the next rank. These are detector strength and distance to the nearest healthy crop. A training crop can never match another crop from its own photo. Locations are excluded.
5. Require the winning edit to beat the intact score by more than any training example and by more than zero. For shortages and substitutions reuse the [free space estimate](SHARED_FREE_SPACE.md). For extras use the learned outlines of the overrepresented type. Otherwise retain regional color coverage. The decision to draw these particular outlines is still hand-designed.

The optional verification step rejects a shortage if the last expected candidate looks as familiar as a healthy part, and rejects an extra if the next candidate looks unfamiliar. The distance limit is the largest observed across training and healthy validation parts. Substitutions require at least the minimum training identity confidence. The count comparison disables substitution alarms after verification, keeping the classifier fixed.

## Results on 341 screw bag photos

Each pair shows seeds 42 and 7. A hit means that at least one highlighted pixel overlaps the defect. Pooled Dice gives large defects more weight. See the [complete report](shared_dense_mobile.txt) for per-photo means and counts.

| Check | Logical hits / 137 | Logical pooled Dice | Structural hits / 82 | Structural pooled Dice | Combined pooled Dice |
|---|---:|---:|---:|---:|---:|
| Regional coverage | 0 / 1 | 0.000 / 0.086% | 6 / 7 | 11.879 / 13.664% | 0.273 / 0.585% |
| Learned edits | 51 / 50 | 81.484 / 81.334% | 12 / 12 | 2.649 / 4.392% | 75.505 / 75.752% |
| Verified count changes only | 22 / 21 | 27.081 / 27.081% | 8 / 9 | 5.059 / 7.180% | 25.917 / 25.827% |
| Verified with substitutions | 45 / 43 | 73.478 / 71.865% | 8 / 9 | 5.059 / 7.180% | 70.848 / 68.845% |

All four methods raised zero and two alarms on 122 healthy test bags. The inventory classifier itself raised four and one alarms on 60 healthy validation bags. Verification reduced those to one and zero. Restoring substitution alarms recovered 23 / 22 logical hits without changing any structural score.

**Why the strong pooled result is misleading.** Mean logical Dice per defective bag reached only 33.579 / 33.551% with the learned edits. Large empty-space annotations account for much of the gain. Most logical photos remain completely missed. On physical defects more hits came with much worse outlines. A stained part in bag 041 and a blocked opening in 074 both produced shortage warnings after verification. A separate exploratory search using normalized template correlation also gave these parts scores within the range of background matches. A useful next test is to teach the network to distinguish damage from absence explicitly.

This is retrospective development on the same benchmark. The detector learns from healthy photos, but inspecting test failures influenced the experiments. The earlier pushpin results and the other products' coverage predictions are unchanged by this experiment because their count checks failed.

## Reproduce

Run from the repository root with the five extracted collections in this order. The [report](normal_parts/shared_dense_mobile_report.py) relearns the models from photographs. It reads defect masks only for scoring.

```bash
python -m normal_parts.shared_dense_mobile_report ~/Downloads/juice_bottle \
  .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors}
python -m unittest tests.test_shared_dense_mobile
```
