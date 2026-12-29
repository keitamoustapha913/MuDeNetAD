# Finding extra objects under transparent packaging

A bag can contain the right inventory plus a faint foreign object. In two of the largest remaining misses after the [length review](SITE_SPAN_REVIEW.md), both training runs overlooked extra material. We used these failures to choose the experiment. This is retrospective development on a familiar benchmark.

## What the network sees

We used the same 163 normal training bags with two usable elongated contours. We sampled apparently empty patches and blended in rotated pieces from the normal objects. We varied size, brightness, transparency and edge softness. The pasted shape supplies its own training mask. One crop in six stays clean. Pixels in known occupied areas are excluded from the loss.

The [small convolutional network](normal_parts/site_blended_parts.py) takes grayscale intensity and three measures of local contrast. It predicts how likely each location is to contain added material. No real defect annotation enters the fit.

## When a prediction can change

The [length review](normal_parts/site_span_review.py) still takes precedence when it confirms the expected lengths. If it cannot confirm them, the new check can inspect the remaining space. It excludes the compact parts and both estimated directions of each elongated part. It ranks connected regions by their texture and learned probability, giving no weight to the outer margin. A candidate must exceed 1.5 times the largest score on the 60 healthy validation bags.

A new warning requires plausible lengths from the original measurement. A replacement for an existing length warning requires a dim candidate relative to the upper quartile of normal aligned views. Strong evidence for a third elongated part or an unexpected compact count prevents this correction. Earlier, more specific damage outlines retain priority.

These choices still encode assumptions about the scene. The confidence multiplier, crop sizes, spatial exclusions and decision rules are engineered. This experiment extends the existing inventory route and does not establish that one network can discover all product structures independently.

## Results on 341 screw bags

Pairs show seeds 42 and 7. Pooled scores include false positives on healthy photos.

| Metric | Previous length review | With blended parts |
|---|---:|---:|
| Logical Dice | 91.800 / 90.928% | 91.800 / 90.928% |
| Structural Dice | 71.048 / 63.300% | 74.085 / 68.964% |
| Combined Dice | 91.410 / 90.458% | 91.458 / 90.554% |
| Mean structural Dice per damaged photo | 56.380 / 54.195% | 59.918 / 58.582% |
| Damaged photos with overlap out of 82 | 63 / 63 | 67 / 68 |
| Healthy alarms out of 122 | 1 / 8 | 1 / 8 |

Every changed final mask recovered a previously missed defect. The two runs found 6,839 and 12,529 additional annotated pixels. Neither lost any overlap or changed any healthy or logical prediction. Removing one bag at a time left a minimum structural gain of 1.71 and 3.98 percentage points. The outline on one of the two largest misses still covered only 1,070 of 4,985 annotated pixels in the first run.

## Five-product standalone results

| Metric | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 88.665% | 88.584% |
| Pooled structural Dice | 86.075% | 84.946% |
| Pooled combined Dice | 88.410% | 88.245% |
| Mean combined Dice per defective photo | 66.511% | 66.091% |

Thirteen of 15 product-level targets pass. Screw bags and pushpins still fall short of 85% structural Dice. Across all five products the runs completely missed 124 and 127 of 432 damaged products and 41 and 43 of 561 logical cases.

## Does the network help?

We replaced every predicted probability with one, recalibrated on healthy bags and reran the color check. This leaves texture, spatial exclusions and the same decision logic. Texture alone reached 73.039% and 67.975% structural Dice. The learned probabilities improved pooled structural Dice by about one point in both runs and preserved the original logical predictions.

Texture alone reached one additional damaged bag per run and scored slightly higher on mean structural Dice per damaged photo (60.121% and 58.659%). It also lowered individual logical Dice on two bags in the first run. The network improved total pixel overlap while losing some sensitivity relative to texture alone.

## Verification and reproduction

We reloaded the screw bag images and reused prior discovery and transfer inputs. We reran the template, profile, damage and color stages at both seeds. A separate fit using cached detections and newly computed template locations reproduced all 341 pre-color pixel count rows per seed. The color check left one additional changed prediction at its original final result. We verified reference areas across all 1,568 photos, retaining previous results for the four products outside this route. We did not retrain the complete five-product pipeline.

For a full evaluation, set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --blended-parts "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```
