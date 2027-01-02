# Predicting what should extend beyond a colored part

The [previous network](SHARED_SITE_BACKGROUND.md) learned cuts only inside the colored silhouette. Across 81 damaged pushpin trays, just 10,077 of 32,867 annotated pixels lay inside the visible color mask. In 23 photos there was no overlap. Expanding the mask three pixels in each direction covered 14,984 pixels and still missed 17 photos. These counts describe the visible mask at test time. Missing material can fall outside it even when the original part was brightly colored.

## Learning the exterior from healthy parts

We used the [same count check](SHARED_SITE_LIMITS.md) across all five products. Only pushpins qualified. The [new experiment](normal_parts/shared_site_completion.py) uses 1,440 individual components from 96 normal training images. It receives no grid coordinates, part lengths, tip labels or defective training examples.

1. Find each colored component's center and long axis from its pixels. Rotate a square crop to put that axis horizontally. Derive the crop size from median component area. Include both half-turn orientations because the axis alone cannot tell which end is which.
2. Estimate visible bright pixels relative to the median and 98th percentile of each grayscale crop. Exclude the recurring colored body and a two-pixel margin. Keep positions where brightness recurs more than halfway from the exterior median frequency to the highest frequency. This selected 208 positions in a 104 by 104 crop.
3. Compare the average probability of brightness at each position with a small neural network that predicts those same probabilities from the individual silhouette. Train on healthy brightness observations using binary cross-entropy.
4. Look for expected brightness missing even within one pixel. Rank components by the fraction missing, weighting positions by their predicted probabilities or their fourth powers. Mark missing locations above half the component's peak probability, expand by one pixel, then map back to the photo. Keep only the highest scoring component. Each method must exceed its own highest score on 69 healthy validation trays.

Alignment, the brightness rule, the exterior selection and alarm calculation are engineered. This is a separate experiment from the [earlier grid-based tip detector](SHARED_SITE_TIP.md).

## What the network learned

Across 1,035 healthy validation components, mean squared error for predicting exterior brightness fell from 0.24483 for the average template to 0.17884 and 0.17971 for individual predictions. The body shape gives useful information about the exterior.

Pairs below show seeds 42 and 7. A hit means at least one correct pixel. The uncalibrated rows show what happens when we always take the strongest candidate, including on healthy photos. They measure ranking and outline quality and would raise too many alarms for use as inspectors.

| Method | Structural Dice | Mean Dice per damaged photo | Hits of 81 | Healthy alarms of 138 |
|---|---:|---:|---:|---:|
| Average, fourth power, uncalibrated | 4.666 / 4.666% | 10.304 / 10.304% | 24 / 24 | 138 / 138 |
| Neural, fourth power, uncalibrated | 8.871 / 8.543% | 19.214 / 18.497% | 37 / 34 | 136 / 137 |
| Average, fourth power, calibrated | 0.451 / 0.451% | 0.240 / 0.240% | 1 / 1 | 1 / 1 |
| Neural, fourth power, calibrated | 1.661 / 2.017% | 1.970 / 2.246% | 3 / 4 | 0 / 0 |

We also tried accepting either orientation, measuring coverage on the more complete half, and measuring local brightness contrast along the learned band. The first two neural variants each reached one damaged photo per run after calibration. Contrast reached none. These controls changed ranking and alarm scores while retaining the original outline prediction.

The threshold removed 34 / 30 correct overlaps, but relaxing it alone cannot reach defects missed by the highest ranked outline. The next question is how often a correct outline exists among lower ranked components and whether healthy variation in alignment predicts false alarms. The shared inspector remains unchanged. This retrospective test cannot establish transfer across categories.

## Reproduction

Two independent [reports](shared_site_completion_results.txt) matched byte for byte.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_site_completion_report \
  /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
```

Qualification rows list modal count, training and validation matches and eligibility. Coverage gives total, silhouette and expanded pixel counts followed by zero-overlap photo counts in the same order. Prediction rows give crop width, training and validation component counts, selected exterior pixels and the two probability errors. Score rows list logical Dice and hits, structural Dice and hits, combined Dice, healthy alarms and mean structural Dice per damaged photo. Dice values are percentages. The numeric suffix denotes the exponent and raw means before calibration.
