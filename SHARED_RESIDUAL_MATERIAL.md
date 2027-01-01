# Finding extra material in a bag of familiar parts

A silver object can have exactly the colors we expect in a bag of metal parts. The [previous color and inventory experiment](SHARED_RESIDUAL_REPAIR.md) located part of only 15 of 82 physical defects in each run. A promising question was whether the detector could account for the parts it recognized and then tell which leftover pixels looked like another object.

This is a standalone experiment. The [five-product inspector](FIVE_PRODUCT_PROGRESS.md#shared-inspector-results) keeps its existing scores. We applied the same eligibility checks to all five collections. Only screw bags had the stable repeated inventory required by this branch.

## How the detector learns

1. Use the first 96 healthy training photos. Find the four compact parts and the two likely elongated parts using the [existing inventory model](SHARED_RESIDUAL_COUNT.md). Sample bright pixels near their centers as examples of part material. Sample pixels outside the estimated parts as examples of packaging, giving extra weight to bright reflections. These labels are estimates and can be wrong.
2. Train a small neural network on 13 measurements per pixel. They describe brightness, color differences, contrast at four scales and fine texture. The network predicts which pixels resemble part material. Compare it with a simple texture threshold and with the union of both signals.
3. Cover the estimated parts. For elongated matches, allow for uncertain endpoints by extending the longest learned length by the spread of learned lengths. Use the surface classifier when there are extra candidates, falling back to the expected number of top matches when too few qualify.
4. Join nearby leftover pixels and rank connected regions by how many pixels lie inside the packaging, away from seams. Each signal must beat its own largest region across the 96 training and 60 healthy validation photos. Preserve previous warnings and apply the new check only to silent photos.
5. Test whether a bright connected surface can improve the outline. It must cover at least 40% of the starting mask, stay within five times its area and have at least 70% of its boundary near the starting mask. This can recover a reflective surface while leaving a hole in the middle.

The [implementation](normal_parts/shared_residual_material.py) uses hand-chosen sampling widths, feature scales, brightness levels and shape checks. It learns a material classifier from normal photos. It still depends on the earlier detector finding the right parts.

## Screw bag results

Each pair shows seeds 42 and 7, in that order. A hit means at least one predicted pixel overlapped the actual defect. Pooled Dice includes false alarms on healthy images.

| Signal added to the previous model | Structural Dice | Physical hits of 82 | Combined Dice |
|---|---:|---:|---:|
| None | 13.572 / 13.582% | 15 / 15 | 89.781 / 88.763% |
| Texture threshold | 30.940 / 32.469% | 24 / 25 | 89.903 / 88.870% |
| Learned material | 33.227 / 36.705% | 22 / 25 | 89.915 / 88.904% |
| Learned material with expansion | 35.153 / 38.071% | 22 / 25 | 89.924 / 88.905% |
| Both signals | 35.029 / 37.244% | 23 / 25 | 89.930 / 88.905% |
| Both signals with expansion | 36.682 / 38.027% | 23 / 25 | 89.937 / 88.900% |

Using both signals with expansion gave the best structural Dice in the weaker run. Logical Dice moved from 90.675 / 89.669% to 90.698 / 89.669%. Logical hits went from 115 / 115 to 116 / 115 of 137. Healthy alarms remained 1 / 0 of 122.

Texture alone found one more damaged photo in seed 42 and tied in seed 7. Learned material improved pooled overlap over texture alone in both runs. Expansion improved overlap without finding additional photos. In seed 7 expanded material alone narrowly beat the expanded union. No single method won every comparison.

**The expanded union still missed 59 / 57 damaged bags.** It is well below the 85% structural target. A high combined score masks that gap. The next question is how much missed damage lies on packaging edges or inside areas covered by recognized parts, where this search has limited visibility. Benchmark failures guided the design, so these results need blind evaluation.

## Reproduction

Run from the repository root with the five data directories in the order shown.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_residual_material_report verify \
  ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
  .artifacts/five/pushpins .artifacts/five/splicing_connectors
```

The [report](shared_residual_material_results.txt) checks the previous combined method against its archived scores. Each method row gives product, seed, compact count, method, logical Dice, logical hits, structural Dice, structural hits, combined Dice, healthy alarms and mean logical Dice per defective photo. Change rows compare the baseline with the expanded material prediction. They give group, zero-based photo index, annotated pixels, previous overlap and predicted area, then new overlap and predicted area.
