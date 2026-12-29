# Can the material between two regions predict their size?

The [standalone inventory experiment](SITE_CELL_CONSERVATION.md) missed all 108 logical connector cases. Its two region proposals sometimes included part of the wire. Comparing the regions in isolation also missed cases where both ends matched each other but disagreed with the connecting material.

## Learning from normal photos

The [new method](normal_parts/site_pair_attention.py) estimates the probability of belonging to a detected region for each of 512 colors. After thresholding and closing small gaps, we require the second largest region to be consistently larger than the third and the two centers to separate along a common axis. The threshold between the second and third sizes is learned from training images and checked on healthy validation images. We examine the space between the centers for colors concentrated there compared with the outer background. We require their total amount to stay within half to one and a half times the training median on healthy validation images.

Only connectors qualified. The two regions were recoverable in all 360 healthy training and 60 validation photos. A small network assigns attention weights and predicted dimensions to colors. Their weighted average predicts the mean transverse size of the two regions using only the color histogram between them after alignment. Training penalizes prediction error and inconsistent attention mass. Median absolute error on healthy validation photos was 1.03 / 1.02 pixels on the resized 256 by 192 grid, at seeds 42 and 7.

The system checks the number and spacing of regions, the amount of connecting material, differences between the two sizes, and the difference between material positions near the two ends. A final check compares predicted and observed sizes. It uses the maximum healthy error across training and validation. We compare neural prediction with averaging the five closest training histograms.

The colors, sizes and relative positions come from normal images. The two-region assumption, sampling geometry, thresholds, decision order and mask shapes remain engineered. Both absent regions or a separation below half the usual span trigger a whole-frame warning. A missing region uses the median site on the opposite side. Size disagreements mark symmetric bands. Missing material and offset violations mark the gap. These choices reflect retrospective benchmark development.

## Logical localization on connectors

All methods include 119 healthy photos. None raised a healthy alarm. Partial pooled Dice omits 14 whole-frame annotations and keeps all 94 other logical cases and the healthy photos.

| Checks | Pooled Dice (%) | Partial pooled Dice (%) | Mean per defective photo (%) | Overlap / 108 |
|---|---:|---:|---:|---:|
| Count, spacing, amount and matching sizes | 83.967 | 42.669 | 40.716 | 59 |
| Also check relative position | 86.743 | 58.587 | 51.392 | 74 |
| Also predict size from color, seed 42 | 87.389 | 61.551 | 55.052 | 86 |
| Also predict size from color, seed 7 | 87.395 | 61.576 | 55.090 | 86 |
| Five nearest histograms instead | 87.403 | 61.613 | 55.137 | 86 |

The color relationship recovered 12 cases in each run. The simpler predictor matched coverage and had slightly higher mean Dice. Whole-frame cases account for much of the high pooled score. Better measurement of attachment positions and small local violations remains necessary.

## Standalone five-product comparison

| Method | Pooled logical Dice (%) | Mean per defective photo (%) | Overlap / 561 | Healthy alarms / 575 |
|---|---:|---:|---:|---:|
| Conserved foreground and earlier fallbacks | 58.058 / 57.406 | 37.655 / 37.116 | 303 / 302 | 16 / 22 |
| Add paired attention | 71.996 / 71.512 | 48.253 / 47.721 | 389 / 388 | 11 / 17 |

The new branch runs after the stable region check declines. We evaluated eligibility across all five collections. Retraining from disk with the discovered connector group matched the in-memory counts on all 227 healthy and logical connector photos. The 1,136-photo summary reuses the other four collections' scores. This experiment evaluates logical defects only and leaves the stronger hybrid pipeline unchanged.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --pair-attention "${roots[@]}"
python -m unittest discover -s tests -p test_site_pair_attention.py
```

The pair and partial arrays follow the connector table order. The routed aggregate uses the two neural columns.
