# Separating material presence from its outline

The [occupancy check](MIXTURE_OCCUPANCY.md) used the same probability threshold for two questions. Is the expected material still present? Which pixels should be included in the warning? On 22 breakfast photos at seed 42 the detector included 98,364 healthy pixels. It missed 16,402 annotated pixels inside the expected region and 9,740 outside. Reducing the excess area was the larger opportunity.

## Healthy calibration

Keep the presence check unchanged. For each learned material, measure mean classifier probability on healthy validation images inside the same interior used for training, more than 16 pixels from the edge. For a mean probability p above 0.5 and below 1, use half its log odds as the new boundary in log odds. This places the cutoff between an uncertain prediction and a typical interior prediction. Empty interiors and degenerate means retain the original cutoff.

Only the individual material outline uses this threshold. The learned group field answers whether *any* neighboring material fills the space. On the 13 group cases, applying the same rule reduced mean Dice from 89.88% to 89.72% and from 89.93% to 89.61%. We retained the previous group behavior. The choice of midpoint and which decisions use it are engineered and informed by benchmark feedback.

## Incremental comparison

Each pair lists seeds 42 and 7. These 22 logical photos had enough material for individual outlines. The other photos retained their earlier counts.

| Measure | Previous | Calibrated |
|---|---:|---:|
| Mean Dice on 22 photos | 93.18% / 93.62% | 94.70% / 94.74% |
| Incorrectly included pixels on 22 | 98,364 / 86,791 | 44,933 / 40,673 |
| Correctly included pixels on 22 | 857,249 / 854,690 | 835,280 / 832,258 |
| Breakfast pooled logical Dice | 91.26% / 91.38% | 91.54% / 91.57% |
| Breakfast pooled combined Dice | 90.79% / 90.89% | 91.00% / 91.04% |
| Five-product pooled logical Dice | 92.56% / 92.48% | 92.62% / 92.52% |
| Five-product pooled combined Dice | 92.17% / 92.10% | 92.22% / 92.13% |

20 and 19 photos improved respectively. The largest declines were 0.47 and 0.58 percentage points. Precision improved at a cost in recall. Directly using the mean interior probability gave only 93.56% and 93.68% average Dice. A geometric correction for the sampling grid also reduced accuracy, to 92.69% and 93.05%.

After rotating the photos by 90 degrees and using the independently retrained material models, mean Dice on the same 22 examples increased from 92.83% to 94.30% and from 92.09% to 93.45%. This isolated control reuses the photographs. It does not test transfer to new products.

The [archive](normal_parts_mixture_confidence_results.json) stores annotated, overlapping and predicted areas before and after the change. The incremental evaluation reuses prior counts for unchanged stages. Structural predictions, missed photos and healthy alarms did not change. All 15 pooled thresholds held. A fresh end-to-end evaluation and a blind benchmark are separate checks.

## Reproduction

Use the ordered roots and environment in [the setup notes](LIVE_INVENTORY.md). Compare with the same commands adding `--without-interior-confidence`. The isolated commands supply hypothetical whole-region warnings. The full command fits the upstream stages and compares actual pixel counts with the archives.

```bash
python -m normal_parts.mixture_footprint_check "${roots[@]}"
python -m normal_parts.mixture_footprint_check --rotate "${roots[1]}"
for seed in 42 7
do
    python -m normal_parts.live_composition_check "$seed" "${roots[@]}"
done
```
