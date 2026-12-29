# How much of a compartment is unexpectedly empty?

In four breakfast boxes the food occupies less space than usual. The [incoming detector](SITE_CELL_OUTLINE.md) sometimes highlighted a whole material region. In the second run it marked 69,312 pixels on logical photo 048, where the annotation contained 24,526 pixels. We tested whether the part of the tray visible around the food could explain the warning more precisely.

## Learning the normal boundary

The [exposure review](normal_parts/site_exposed_region.py) starts from the [material regions](SITE_MATERIAL_SPREAD.md) that remain after excluding the area containing individually located items. At least two regions must share a connected area of high typical saturation. We estimate that area using Otsu thresholding of the median healthy saturation image at four-pixel spacing. The threshold was 99 on these boxes.

We take examples from inside the typical area and a narrow ring outside it on every sixth healthy training image. A small network learns which side each patch resembles from local averages and deviations of saturation and brightness. It receives no coordinates. We retain background predictions inside the typical area only if connected to the outside, so isolated bright spots do not count as exposed tray.

For each material region we measure the fraction of exposed background. Every fraction must exceed its maximum across 351 healthy training and 62 healthy validation boxes while remaining below half. This targets partial shortages across neighboring materials. We preserve empty predictions and warnings at least as large as the entire typical area. These are engineered decisions.

## Breakfast box results

Pairs show seeds 42 and 7. Both outline options use the same neural review decision. The direct option uses the saturation threshold for the final contour.

| Method | Pooled logical Dice (%) | Mean logical Dice on 83 photos (%) | Pooled combined Dice (%) |
|---|---:|---:|---:|
| Incoming | 87.555 / 86.508 | 83.785 / 82.727 | 87.258 / 86.233 |
| Direct contour | 88.130 / 88.182 | 84.992 / 84.846 | 87.699 / 87.510 |
| Neural contour | 88.060 / 88.167 | 84.833 / 84.816 | 87.645 / 87.499 |

| Logical photo | Incoming Dice (%) | Neural contour Dice (%) |
|---|---:|---:|
| 048 | 51.5 / 21.9 | 76.8 / 79.4 |
| 049 | 56.3 / 49.8 | 81.4 / 83.7 |
| 050 | 65.1 / 57.2 | 82.0 / 84.9 |
| 051 | 60.6 / 28.8 | 80.1 / 83.1 |

The direct contour performed slightly better on every changed case. The results support looking for exposed background and do not establish an advantage to neural segmentation. The test failures informed development.

## Verification

As a separate check, we calibrated each outline option on its own healthy fractions and tested all 275 boxes without the incoming area check. Both selected the same six logical photos at each seed, including two large swaps (000 and 001). Neither selected a healthy or physically damaged box. The area check retained the original swap warnings.

We reused upstream predictions and material models, loaded the normal box images and fitted the new classifier twice per seed across exploration and replay. Only breakfast boxes supplied the required mixture. We checked order, truth areas and overlap bounds for all three methods across 1,568 photographs per seed. All 15 pooled targets passed in both runs. These are retrospective results.

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
python -m normal_parts.site_set_route "${roots[@]}" --exposed-region
python -m unittest discover -s tests -p test_site_exposed_region.py
```
