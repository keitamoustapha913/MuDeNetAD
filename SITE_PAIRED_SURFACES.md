# Inspecting the surfaces of paired components

An extra connector once caused the standalone detector to mark all 204,800 pixels. The extra part occupied 7,784 pixels. The new review marks the middle body in that photo, covering 8,686 pixels with 7,470 correct. A second common error was highlighting a large rectangle around a wire when only its color was unusual.

## What the review learns

The optional review runs after [pair attention](SITE_PAIR_ATTENTION.md) accepts a collection. It uses the inferred axis to align the pair. It requires two reliably separated bodies in the normal photographs. If that check fails it keeps the previous predictions.

1. Fit rotated boxes to broad foreground regions. Turn both inward-facing edges the same way and resize each surface to a common grid.
2. Group normal surfaces by gaps in their heights. Estimate a typical color pattern for each group from the training photos. Use the strongest and weakest average color channels to describe that pattern.
3. Compare each observed surface with its expected pattern. A narrow local change can mark one strip. Widespread color loss or an unusually wide split can mark the whole body.
4. Learn typical link colors from continuous ridges between the bodies. Trace a link with an unfamiliar color only if the matching region spans most of the gap. Check for detached fragments and bulky objects left over after excluding the two bodies.

No product name, test annotation or image index enters the prediction function. The review uses normal training and validation photos for calibration. It is an engineered addition to a neural pipeline. We designed the foreground thresholds, alignment, gap checks and outline rules after inspecting benchmark errors. The review assumes a dark background, separated bodies, a visible link and fairly consistent camera scale. The two seeds share the same deterministic surface review.

## Results

Pairs show seeds 42 and 7. The baseline is the [material interleaving experiment](SITE_MATERIAL_INTERLEAVING.md).

| Connector metric | Before | With surface review |
|---|---:|---:|
| Pooled logical Dice | 87.389 / 87.395% | 87.389 / 87.395% |
| Pooled structural Dice | 25.626 / 25.626% | 86.480 / 86.480% |
| Pooled combined Dice | 82.011 / 82.017% | 87.340 / 87.346% |
| Mean structural Dice per damaged photo | 14.486% | 43.130% |
| Structural misses | 50 of 85 | 43 of 85 |
| Healthy alarms | 0 of 119 | 0 of 119 |

The review changed 43 damaged photos. Dice improved on 42. On one, the new warning covered 3,564 pixels and missed the actual damage entirely. Seven previously missed defects gained overlap. All healthy and logical predictions stayed unchanged. Structural predictions covered 226,934 pixels, including 210,448 of the 259,765 annotated pixels. Removing any one damaged photo leaves at least 85.596% pooled structural Dice. This sensitivity check does not address the high miss rate on small defects.

| Five-product standalone results | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Juice bottle | 83.065 / 83.065% | 64.379 / 64.379% | 80.410 / 80.410% |
| Breakfast box | 84.757 / 85.140% | 72.726 / 73.394% | 81.661 / 82.130% |
| Screw bag | 91.019 / 90.218% | 12.238 / 10.997% | 89.258 / 88.523% |
| Pushpins | 91.545 / 91.168% | 17.483 / 17.402% | 90.330 / 89.706% |
| Splicing connectors | 87.389 / 87.395% | 86.480 / 86.480% | 87.340 / 87.346% |
| **All five** | **87.750 / 87.529%** | **67.581 / 67.919%** | **85.565 / 85.414%** |

Eleven of 15 pooled targets pass at both seeds. The four remaining targets are structural. Mean combined Dice per defective photo was 48.989 / 49.180%. There were 61 / 63 logical misses, 281 / 276 structural misses and 10 / 14 healthy alarms. Generalization to unfamiliar products remains untested.

## Verification and reproduction

We reloaded the connector photos from disk and reran the changed branch using its existing discovered group. All 312 pixel-count rows matched the prototype for both seeds. We reused the other four collections' predictions, checked reference areas on all 1,568 photos and reproduced the aggregate results with a separate evaluator. We did not rerun the entire pipeline from scratch.

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --paired-surfaces "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

This includes material interleaving. The earlier options keep their original behavior.
