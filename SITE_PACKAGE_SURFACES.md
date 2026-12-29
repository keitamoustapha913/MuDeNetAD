# Finding damage outside the expected inventory

The [previous standalone detector](SITE_CELL_EXTENSIONS.md) could count the contents of a bag even when the packaging was torn. A correct count gave it little reason to inspect the space between parts. When a broken part confused the count, it sometimes highlighted every visible part. Both errors hurt pixel overlap.

## What changed

The optional [package review](normal_parts/site_package_surfaces.py) uses the existing neural part maps and the scale of discovered components. It calibrates on normal images without defect labels. A collection with no detected circular openings in validation skips this review.

1. Estimate the background from the training image borders. Fit four sides to the dominant enclosure in each image, discarding outliers. Compare the largest patch of background visible inside the enclosure with normal validation examples. Extend a suspicious patch toward the edge to outline a tear.
2. Measure the inside radius of candidate rings in many directions. When an opening is unusually large compared with validation, outline the material between the inner edge and the outer texture transition. This can replace an existing warning.
3. Look for connected texture outside the predicted parts. Compare its area with the largest unexplained patch on healthy validation images. Like the opening check, this runs only for empty predictions or warnings covering all visible parts.
4. For broad warnings, inspect compact centers, broken edges and reflections near the ends of elongated neural masks. Compare the stronger end reflection with a fraction of the normal median. Mark both ends when orientation is uncertain. This can mark the intact end too.

The geometry, contrast cutoffs and decision order are hand-designed. The network supplies the component evidence. The review does not yet learn these decisions directly. Benchmark failures informed development, so these are retrospective results.

## Screw bag results

Pairs show seeds 42 and 7 on the same 341 photographs.

| Metric | Previous | Package review |
|---|---:|---:|
| Pooled logical Dice | 91.019 / 90.218% | 91.109 / 90.293% |
| Pooled structural Dice | 12.238 / 10.997% | 51.839 / 47.112% |
| Pooled combined Dice | 89.258 / 88.523% | 90.405 / 89.531% |
| Mean structural Dice per damaged photo | 10.640 / 10.391% | 35.362 / 32.010% |
| Structural misses out of 82 | 55 / 55 | 36 / 38 |
| Healthy alarms out of 122 | 10 / 14 | 10 / 14 |

The review recovered 19 and 17 previously missed defects. No previously overlapping case lost all overlap. One logical case at seed 7 fell from 6.45% to 2.56% Dice. Structural overlap was 81,953 and 73,983 pixels against 148,078 annotated pixels, with 144,258 and 137,497 predicted pixels on damaged bags. Pooled scores also count false positives on healthy photos.

## Five-product results

| Metric | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 87.779% | 87.553% |
| Pooled structural Dice | 71.210% | 71.337% |
| Pooled combined Dice | 85.992% | 85.816% |
| Mean combined Dice per defective photo | 56.188% | 55.591% |

Eleven of 15 pooled targets pass. The standalone system still misses 201 and 207 of 432 damaged products and 61 and 63 of 561 logical cases. Learning to distinguish damage from healthy variation remains an open problem.

## Verification

We reloaded the screw bag images and ran the integrated branch at both seeds using existing discovered groups and transfer inputs. A separate replay using cached neural maps matched all 341 sets of pixel counts at both seeds. The first version allowed uncertain end warnings to override strong residuals. Giving the residual priority changed three seed 42 predictions and recovered one lost overlap. We verified that final change by replaying the review on cached maps, recounted changed masks, checked reference areas on all 1,568 photos and reproduced the totals with a second evaluator. The other four products retained their previous predictions. We did not retrain the full pipeline from scratch.

To run from the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction), use

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --package-surfaces "${roots[@]}"
python -m unittest discover -s tests -p 'test_site_package_surfaces.py' -q
python -m unittest discover -s tests -p 'test_site_visible*.py' -q
python -m unittest discover -s tests -p 'test_site*completion*.py' -q
```
