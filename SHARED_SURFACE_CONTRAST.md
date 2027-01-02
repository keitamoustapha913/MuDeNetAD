# Finding exposed material on a fruit surface

Five of the seven breakfast boxes completely missed in the first run had damage on the same kind of fruit. On box 047 a yellow patch interrupted the reddish surface. The healthy examples contain both colors, fruit stems and natural creases. A rare color or a dark spot alone was weak evidence.

## What the inspector learns

The [surface review](normal_parts/shared_surface_contrast.py) uses the existing inventory model to locate items and group them by appearance. Only breakfast boxes supplied suitable groups across the five products. The first 96 healthy training photos supplied 288 crops across two groups. Each crop is resized to 80 by 80 pixels.

For each group, a small neural network learns to tell whether a point and its surroundings belong together. It sees the average and variation of each color channel in five windows from 3 to 37 pixels wide, plus differences between successive windows. To make practice mismatches we keep the wider windows and replace the smaller ones with measurements from another sampled point in the group. Real defects and their annotations never enter fitting or calibration.

The network averages positive mismatch scores over a 19 by 19 window. A separate check looks for places where red increases while green decreases or vice versa. It measures opposing gradients at two blur scales. For each item group and each check we record the largest response on healthy training and validation crops. The joint rule requires both peaks to exceed their limits on the same item. The peaks can occur at different points.

For an accepted item, Otsu thresholding separates the red minus green values into two groups inside the central seven eighths of the crop diameter. We take the less common group and select the connected patch with the strongest total evidence. Each check contributes its map divided by its peak. We add the patch to any existing warning, including a warning elsewhere in the image.

The channel pair, scales, crop limits, minority assumption and combination rule are hand-designed. We explored alternatives using benchmark errors, including the outline of box 047. Results are retrospective.

## Results across 275 breakfast boxes

The two runs use seeds 42 and 7 on the same photographs. Structural Dice includes false positive pixels on healthy products. The mean gives every damaged photo the same weight.

| Method | Structural Dice | Mean structural Dice | Hits of 90 | Healthy alarms of 102 |
|---|---:|---:|---:|---:|
| Previous | 90.193 / 90.153% | 71.678 / 69.428% | 83 / 82 | 1 / 1 |
| Neural context alone | 89.439 / 88.988% | 70.620 / 68.706% | 84 / 83 | 4 / 8 |
| Opposing gradients alone | 90.272 / 90.232% | 72.723 / 70.245% | 84 / 83 | 1 / 1 |
| Both | 90.272 / 90.232% | 72.723 / 70.245% | 84 / 83 | 1 / 1 |

**One photo accounts for the gain.** The new patch on box 047 covered 2,217 of 2,391 damaged pixels and 106 healthy pixels. Its Dice was 94.06%. In the second run, 1,312 unrelated warning pixels elsewhere remained, bringing the whole photo to 73.58%. Both runs previously scored zero. The other 1,567 test predictions stayed unchanged in each run, including every logical prediction. The three other punctures and the narrow cut on this fruit type remain difficult.

The opposing gradient peak exceeded the healthy maximum by only about 3%. The network on its own raised extra healthy alarms and reduced pooled scores. The test comparison cannot attribute the improvement to neural learning.

## Does the network prevent false alarms?

The [additional check](shared_surface_contrast_audit.txt) ran this review alone with empty starting masks on 255 healthy training photos excluded from fitting and calibration of this review. The neural check flagged 10 / 7, the gradient check flagged 1 / 1, and the combined review flagged 0 / 0. We retained the combined review because it avoided that extra alarm in both runs. These are the same 255 photos twice and other experiments may have seen them. This is limited evidence about false alarms, with no evidence about sensitivity on new damaged products.

## Reproduction

The [five-product report](shared_surface_contrast.txt) replays the archived masks with the alignment, component, material and independent connector reviews. The second command refits the new review and tests the reserved healthy images.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.shared_surface_contrast_report ~/Downloads/juice_bottle \
  .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors}
python -m normal_parts.shared_surface_contrast_audit .artifacts/cross/breakfast_box
```
