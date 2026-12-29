# Where could a missing part have been?

The [deficit review](SITE_DEFICIT_REVIEW.md) restored a missing-part warning. A separate problem affected 48 logical bags per run. The old occupancy network learned where loose parts can move from a common support mask. That mask depended on extreme locations from the top ranked candidates, even when the detector rejected those candidates. At seed 7 one such point reached 84% of the package width. The furthest confident point reached about 78%. The package also moves between photos.

## Estimating the area from healthy examples

1. Estimate a rectangular frame around each healthy product from its contrast with the image border. Decline if a frame is missing or frame sizes vary too much.
2. Express confident compact part centers in their own frame coordinates. Reuse the [enclosure estimator](normal_parts/site_enclosure.py) to exclude wide margins where parts never appear. The crop scale and expected count come from healthy images. Both runs estimated the same excluded margin of 106.61 pixels.
3. Produce an approximate area mask per training photo. A convolutional network learns these masks from color and normalized image coordinates. At inspection time it predicts the area directly. A control instead recomputes the rectangle on the new photo.
4. Subtract the pixels occupied by the existing inventory network. Only replace a broad prediction that still equals the previous free-area mask. This preserves existing local damage checks.

The model receives no product names, component coordinates or real defect masks. The frame assumption and margin rule remain engineered. The network learns to reproduce approximate labels. This does not establish that it can discover the geometry without that supervision.

## Comparison

Mean Dice on the same 48 missing-part photos per seed.

| Area estimate | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous network | 91.14% | 91.38% |
| Frame measured directly | 95.03% | 94.88% |
| Learned from per-photo estimates | 94.95% | 95.03% |

The learned estimate improved every one of the 48 outlines at each seed. The smallest gains were 2.69 and 1.71 percentage points. Neither new method consistently beat the other. The principal improvement came from the per-photo spatial target and confidence filtering. We also inspected alternative margins and ways to remove occupied pixels during development. The reported network keeps the earlier occupancy predictions to isolate the area change.

## Does the predicted area follow the photo?

Shift each of 60 healthy validation images by 12 pixels in each cardinal direction and compare the new predicted area with the original prediction shifted by the same amount. At seed 42, mean Dice ranged from 99.37% to 99.96% across directions. At seed 7 it ranged from 98.91% to 99.94%. Keeping the original prediction fixed gave 96.48% to 97.14%. This measures consistency under translation. It does not measure agreement with an independently annotated boundary.

## Results and reproduction

| Screw bag metric | Before, seeds 42 / 7 | Learned, seeds 42 / 7 |
|---|---:|---:|
| Pooled logical Dice | 90.447 / 90.744% | 94.131 / 94.242% |
| Mean logical Dice per photo | 80.84 / 81.27% | 82.17 / 82.55% |
| Pooled combined Dice | 90.344 / 90.641% | 93.961 / 94.069% |
| Mean combined Dice per photo | 79.31 / 79.49% | 80.14 / 80.29% |

The [paired counts](site_accessible_area_counts.csv) use the [previous masks](site_deficit_review_counts.csv) with a new area estimate fitted separately for each seed. Neither structural nor healthy predictions changed. The other four products retain their earlier counts. Use the [shared command](SITE_INVENTORY_TOTALS.md#reproduction) with `--accessible-area learned` or `--accessible-area direct`. Omit that option to reproduce the preceding comparison. Results are retrospective.

Fresh end-to-end screw bag runs with the learned area reproduced all 682 per-photo records across seeds 42 and 7. We compared predicted area, annotated area and overlap for every healthy and defective photo. The earlier deficit review without the learned area was also independently reproduced on all 341 photos at seed 7.
