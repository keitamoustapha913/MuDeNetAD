# Learning the shape of an object that moves inside a compartment

In one broken pushpin photo, the earlier detector marked 11,278 pixels because the compartment looked almost empty. The missing piece covered only 466 pixels. At seed 42 the new detector marked 522 pixels and got 433 of them right. On another broken pin it got only 53 of 473 pixels right. Reconstructing the direction of a broken object is still difficult.

## What changed

The existing neural foreground model learns which colors move while occupying a similar area in each compartment. The new optional step uses this information at the original image resolution.

1. Estimate how often each color appears inside the discovered compartments. Reject colors mostly found outside. Include similar shades that consistently occur inside. This matters because one training run initially treated gray dividers as objects and flagged 40 healthy photos.
2. Collect normal objects close to the typical area. Align their longest axes and orient them using the brightness at either end. Average the silhouettes and record the usual contrast near the brighter end. No locations or product names are supplied.
3. For an unusually small fragment, try rotations of the learned shape and mark the portion that appears missing. For an overfilled compartment, check whether removing a matching object leaves a solid rectangular insert. An extra intact pushpin can still trigger the original inventory warning.
4. Learn the background and the distribution of normal colors. Look for large regions left unexplained by the moving objects and for connected patches of unfamiliar colors. Calibrate their sizes on healthy validation images.

The learned shape and color distributions depend on normal images. The criteria for selecting fragments, the orientation search, the rectangularity check and several thresholds are engineered. This approach assumes recurring compartments with a similar mobile object and a stable background. We examined test failures while developing it. These results do not establish blind generalization.

## Pushpin results

Pairs show seeds 42 and 7 on the same 310 photos. The baseline is the [paired surface experiment](SITE_PAIRED_SURFACES.md).

| Metric | Before | With cell surfaces |
|---|---:|---:|
| Pooled logical Dice | 91.545 / 91.168% | 91.545 / 91.168% |
| Pooled structural Dice | 17.483 / 17.402% | 73.823 / 72.349% |
| Pooled combined Dice | 90.330 / 89.706% | 91.286 / 90.897% |
| Mean structural Dice per damaged photo | 6.092 / 7.223% | 46.990 / 44.548% |
| Damaged photos with any correct overlap | 10 / 13 of 81 | 46 / 43 of 81 |
| Healthy alarms | 0 / 0 of 138 | 0 / 0 of 138 |

The review recovered 36 and 30 complete misses. No individual Dice score fell in either run. The two runs predicted 24,752 and 23,739 structural pixels with 21,268 and 20,477 correct out of 32,867 annotated pixels. The remaining misses include all 16 bent-tip examples. The next step is to learn the normal shape and direction of thin extensions even when their colors differ from the main body.

## Across all five products

| Pooled metric | Seed 42 | Seed 7 |
|---|---:|---:|
| Logical Dice | 87.750% | 87.529% |
| Structural Dice | 68.256% | 68.712% |
| Combined Dice | 85.642% | 85.510% |

Eleven of 15 product-level pooled targets pass. Juice bottles, breakfast boxes, screw bags and pushpins still fall short of 85% structural Dice. Mean combined Dice per defective photo reached 52.325% and 52.225%. The two runs missed 245 and 246 of 432 damaged products and 61 and 63 of 561 logical defects. Healthy alarms remained at 10 and 14 of 575.

## Verification and reproduction

We reran the changed pushpin branch from disk with its previously discovered group. A second run reproduced all 310 per-photo counts for both seeds when we counted the predicted and overlapping pixels directly. We retained the other four products' previous predictions, checked annotation areas on all 1,568 photos and reproduced the five-product metrics with the separate route evaluator. We did not retrain the complete pipeline from scratch.

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --cell-surfaces "${roots[@]}"
python -m unittest discover -s tests -p 'test_site_cell*.py' -q
python -m unittest discover -s tests -p 'test_site*completion*.py' -q
```

This option includes paired surfaces. The first control column retains the simple color threshold. Only the two neural foreground columns receive the new review.
