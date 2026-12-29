# Checking where elongated parts end

The [surplus part review](SITE_SURPLUS_PARTS.md) removed the largest false alarm on a healthy bag. Many remaining alarms came from screw lengths. The original detector chose a direction near each screw head. A small angle error there could lead the detector off the shaft before it reached the tip. It could also follow a reflection or a neighboring object beyond the actual tip.

## A second measurement

We reused the 163 healthy training bags where the detector could estimate two distinct spans from contours. No one labeled the endpoints by hand. We aligned these examples and calculated the median appearance for each length. In the aligned strips, the two typical endpoints were at columns 58 and 86.

The [new review](normal_parts/site_span_review.py) tests 120 directions around each of the two detected centers. It compares the contrast across the entire object with both learned appearances. Once it chooses a direction, a small convolutional network estimates which columns belong to the object. During training it sees shifted and reflected strips. A single cut divides occupied columns from the rest. We choose the cut that agrees best with the network's probabilities.

If the two estimated lengths disagree with the normal pair, the earlier warning stands. Otherwise we inspect the surrounding area. A bag with two correct screws can still contain a foreign object.

## Looking for unexplained texture

We cover the expected compact pieces and both measured shafts, then look for connected texture in the remaining space inside the learned enclosure. We calibrate the largest ordinary patch on healthy validation bags where the second measurement confirms both lengths. If fewer than half qualify, we skip the review.

An unusually large patch can trigger a new warning or replace a mistaken length outline. We preserve independent evidence of a third object when a normal pair alone cannot explain the alarm. Existing compact inventory decisions and more specific damage outlines take priority.

The method still assumes two elongated parts and uses engineered angular sampling, shape and texture rules. We inspected benchmark errors during development. A blind test is needed to establish generalization.

## Screw bag results

Pairs show seeds 42 and 7 on the same 341 bags.

| Metric | Previous standalone model | With span review |
|---|---:|---:|
| Pooled logical Dice | 91.669 / 90.855% | 91.800 / 90.928% |
| Pooled structural Dice | 64.590 / 58.392% | 71.048 / 63.300% |
| Pooled combined Dice | 91.222 / 90.306% | 91.410 / 90.458% |
| Mean structural Dice per damaged photo | 53.002 / 50.057% | 56.380 / 54.195% |
| Logical photos with overlap out of 137 | 132 / 130 | 134 / 132 |
| Damaged photos with overlap out of 82 | 60 / 60 | 63 / 63 |
| Healthy alarms out of 122 | 9 / 13 | 1 / 8 |
| Pixels flagged on healthy photos | 14,802 / 19,458 | 389 / 14,023 |

Each run recovered two logical and three physical defects. No individual Dice score fell. The final color check retained its previous result on one additional damaged bag that the new review found. The two seeds still differ substantially on healthy bags.

Excluding all healthy photos, pooled Dice on the 82 damaged bags rose from 68.08% to 71.15% and from 62.49% to 66.51%. The final predictions overlapped 97,109 and 91,855 of the 148,078 annotated pixels. Removing each bag in turn from the standard pooled comparison left a minimum structural gain of 5.68 and 3.76 percentage points.

## Five-product standalone results

| Metric | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 88.665% | 88.584% |
| Pooled structural Dice | 85.914% | 84.638% |
| Pooled combined Dice | 88.395% | 88.215% |
| Mean combined Dice per defective photo | 66.219% | 65.729% |

Thirteen of 15 product-level targets pass. Screw bags and pushpins remain below 85% structural Dice. Across all five products the runs missed 41 and 43 logical cases and 128 and 132 physically damaged products.

## Verification

We reloaded the screw bag images, reused the existing discovery and transfer inputs and reran the template, profile, visible part, damage and color stages. A second fit of the span network used cached detections and newly computed template locations. Recounting its masks reproduced all 341 rows per seed before the color check. We verified reference areas on all 1,568 photos, using the [previous evaluation](SITE_SURPLUS_PARTS.md) for the other four products. The entire five-product pipeline was not retrained.

For a full run, set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --span-review "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```
