# Can healthy compartments teach a network how much belongs in each one?

The [previous experimental review](SHARED_EXTENT.md) overlapped 23 / 32 of 91 logical pushpin defects and flagged 28 of 138 healthy photos at both training seeds. Looking at broad regions mixed several independent compartments. We tested the same repeating-pattern check on the healthy training photos of every product.

## How it works

The [cell model](normal_parts/shared_cells.py) reuses the existing lattice finder. On the mean image at a long edge of 320 pixels, it looks for regularly spaced peaks of brightness along both axes. It requires three or more lines per axis and refines each position in individual images. Only pushpins qualified. The 372 healthy training photos yielded five columns and three rows, or 5,580 compartment examples. No component coordinates, object colors or grid dimensions were supplied. The detector still assumes bright, approximately axis-aligned dividers and uses fixed peak and spacing settings.

For each cell, subtract the median healthy crop. A small network converts the three channel differences at each pixel into a positive weight. We train the average weight to be one for every healthy cell and zero for a crop identical to the median. One is a normalization convention. This assumes consistent contents and does not infer a literal object count. The minimum and maximum on separate healthy validation cells define the expected range. Too little weight highlights the cell interior. Too much highlights high-weight pixels using Otsu thresholding.

Two controls replace the network with color distance or randomly redistribute pixels among training cells. Both use the same calibration and outline procedure.

## The missing dividers

The cell detector missed logical cases 062–069 and 076–080. All thirteen involved narrow strips between cells. A [second network](normal_parts/shared_dividers.py) learns to distinguish samples centered on a divider from samples displaced seven pixels to either side. Each line segment receives the median score across 32 samples along its length. Below the healthy validation minimum we mark the intervening strip. The final mask is the union of cell and divider predictions. The brightness control takes the brightest point in each profile using its weakest color channel and the same median and calibration.

## Results on pushpins

Percentages and counts use seeds 42 / 7. A hit means at least one correct pixel. A clear healthy photo has no predicted pixels.

| Method | Logical Dice | Mean logical Dice | Hits / 91 | Healthy alarms / 138 |
|---|---:|---:|---:|---:|
| Previous | 28.08 / 25.53 | 7.07 / 8.94 | 23 / 32 | 28 / 28 |
| Color distance | 91.69 / 91.69 | 73.29 / 73.29 | 77 / 77 | 1 / 1 |
| Shuffled cells | 88.83 / 88.98 | 59.76 / 59.39 | 64 / 64 | 1 / 1 |
| Learned cells | 93.62 / 93.55 | 75.35 / 75.14 | 78 / 78 | 0 / 0 |
| Cells and brightness check | 93.78 / 93.71 | 85.20 / 84.98 | 91 / 91 | 0 / 0 |
| Cells and learned dividers | 93.76 / 93.68 | 85.16 / 84.94 | 91 / 91 | 0 / 0 |

Grouping by compartment explains most of the gain. Intact examples helped the network over both cell controls. The divider network did slightly worse than the brightness control. Pushpin combined Dice reached 90.86 / 90.79 but structural Dice reached only 11.55 / 11.46. Measuring occupancy does little to localize small physical defects.

## Five-product replay

Where discovery qualifies, use the learned cell and divider output even when empty. Reusing the earlier prediction on empty photos would restore the 28 healthy alarms. The other four products use archived predictions. The [report](normal_parts/shared_cells_report.py) checks coverage and annotation sizes across all 1,568 photographs. This comparison is retrospective and separate from the hybrid benchmark. Only one product activated the new model, leaving transfer to other repeated layouts unproven.

| Metric | Before | After |
|---|---:|---:|
| Pooled logical Dice | 55.84 / 53.40 | 63.34 / 61.73 |
| Mean logical Dice | 32.18 / 33.56 | 44.85 / 45.89 |
| Pooled structural Dice | 15.67 / 15.12 | 31.71 / 22.36 |
| Pooled combined Dice | 47.04 / 46.66 | 59.09 / 55.82 |
| Logical overlaps / 561 | 297 / 310 | 365 / 369 |
| Healthy alarms / 575 | 42 / 52 | 14 / 24 |

## Reproduce

Run from the root in the vision environment. The live comparison checks per-photo areas and overlaps, which cannot establish bitwise mask identity.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.shared_cells_check "${roots[@]}" | cmp - shared_cells.txt
python -B -m normal_parts.shared_cells_live "${roots[@]}"
python -B -m normal_parts.shared_cells_report
python -B -m unittest tests.test_shared_cells
```
