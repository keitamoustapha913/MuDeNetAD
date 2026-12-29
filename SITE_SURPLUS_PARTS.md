# Which parts are actually extra?

A fold in a healthy screw bag scored 0.524 as a possible extra part. The threshold was 0.521. That small difference made the detector highlight 9,043 healthy pixels. We also found a bag with a real extra screw where the same kind of mistake hid the screw warning. When a bag actually contained an extra nut or washer, the old detector marked all five compact parts.

## Learning from normal bags

The detector already finds repeated shapes and separates them into two groups by looking for consistent counts. For every normal training photo we keep one additional candidate, the strongest unused match. This gives the model examples of packaging and nearby hardware that can look like parts.

1. Measure brightness and texture in concentric bands around each candidate.
2. Train a small neural network to distinguish the two discovered types and the unused candidates. These training labels are provisional. The model receives no human part names or defect masks.
3. Check separation on healthy validation images. If a real part scores as highly for the unused class as the weakest unused candidate, skip this review.
4. If the detector proposes an extra part, check whether the neural model agrees. When the last match looks like background and the remaining counts are normal, restore the independent decision for elongated parts. That decision can be an empty mask, a localized warning or an abstention. An abstention keeps the original prediction.
5. For a confirmed extra part, compare the counts of each type with the counts learned from normal images. Align the median appearance for the overrepresented type to each matching object. Mark all members of that type because the image alone cannot identify which one was added.

A specific damage outline from the [component edit network](SITE_COMPONENT_EDITS.md) takes precedence. Candidate generation, radial features, the two-type assumption, silhouette threshold and decision order are still engineered. The network learns the distinction between the proposed types and hard negative examples. The procedure uses no product name or fixed component coordinates. Development included inspection of benchmark failures, so a blind test is still needed.

## Screw bag results

Pairs show seeds 42 and 7 on the same 341 bags.

| Metric | Previous standalone model | With surplus review |
|---|---:|---:|
| Pooled logical Dice | 91.109 / 90.293% | 91.669 / 90.855% |
| Mean logical Dice per defective photo | 71.658 / 72.677% | 75.524 / 76.549% |
| Pooled structural Dice | 62.630 / 56.665% | 64.590 / 58.392% |
| Pooled combined Dice | 90.675 / 89.758% | 91.222 / 90.306% |
| Healthy alarms out of 122 | 10 / 14 | 9 / 13 |
| Pixels flagged on healthy photos | 23,845 / 28,501 | 14,802 / 19,458 |

The review changed one healthy photo and 13 logical cases per run. Mean Dice on the 12 cases with extra compact parts rose from 53.83% to 92.01%. The new masks covered 41,437 pixels, overlapping 38,937 of 43,188 annotated pixels. On the extra screw case, the original prediction overlapped 96 pixels. Restoring the elongated-part decision raised overlap to 5,581 and 5,670 of 9,740 pixels. No individual Dice score fell.

**The structural gain came entirely from removing one false alarm.** The 82 physically damaged bags retained identical counts. Both runs still missed 22 of them. The other healthy alarms often came from inconsistent estimates of elongated part lengths.

## Five-product standalone results

| Metric | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 88.622% | 88.560% |
| Pooled structural Dice | 85.464% | 84.299% |
| Pooled combined Dice | 88.338% | 88.169% |
| Mean combined Dice per defective photo | 65.837% | 65.283% |

Thirteen of 15 product-level targets pass. Screw bags and pushpins still fall short of 85% structural Dice. Across all five products the two runs flagged 9 and 13 of 575 healthy products.

## Verification

We reloaded the screw bag images and reran the template, profile, visible part, damage and color checks with existing discovery and transfer inputs. A second fit of the surplus classifier used cached template locations and independent profile decisions. Recounting its changed masks reproduced the predicted, reference and overlapping pixel counts on all 341 bags for both seeds. We checked reference counts on all 1,568 photos, retaining the other four products from the [previous evaluation](SITE_COMPONENT_EDITS.md). We did not retrain the full pipeline.

For a full run, set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --surplus-parts "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```
