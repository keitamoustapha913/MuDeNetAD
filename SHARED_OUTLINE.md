# Can one network repair rough outlines on five products?

In the first screw bag run, 2,579 defective pixels were on completely missed photos. A further 23,255 were missing from partially correct outlines and 19,978 healthy pixels were marked incorrectly. We therefore tried to improve existing outlines.

## A shared neural experiment

We extracted foreground regions from healthy photos, distorted their masks by shifting, cutting, shrinking and expanding them, then trained a convolutional network to recover the original masks from grayscale appearance and the rough mask. At evaluation the crop follows the noisy mask. Using the clean mask to center the crop made the task artificially easy.

A single brightness threshold found 134 validation regions on bags and 25 on bottles, with none on the other products. Sampling both dark and bright areas at five intensity percentiles gave examples everywhere. We compared training on 455 bright bag regions with training one model on a balanced sample of 250 regions per product. The latter repeats some training regions for bottles and boxes. These are automatically generated regions, which can include background.

| Healthy validation product | Regions | Rough mean Dice | Bag training | Mixed training |
|---|---:|---:|---:|---:|
| Juice bottle | 87 | 65.61% | 61.40 / 66.27% | 76.06 / 75.47% |
| Breakfast box | 136 | 63.32% | 72.65 / 73.92% | 74.61 / 73.73% |
| Screw bag | 577 | 64.50% | 77.75 / 78.90% | 74.89 / 75.52% |
| Pushpins | 1,183 | 63.94% | 38.67 / 44.27% | 70.12 / 69.98% |
| Splicing connectors | 2,081 | 65.37% | 67.95 / 74.96% | 81.05 / 81.08% |

Pairs show seeds 42 and 7. Mixed training improved on the noisy input for all five. Both the training population and extraction method changed. This experiment measures simulated mask repair, with a starting mask supplied. It cannot establish independent component discovery or anomaly detection.

## Real screw bag damage

We applied the refinements to nonempty predictions smaller than a tenth of the frame. The neural networks learned to recover a whole foreground region, which can be different from the damaged area. Applying them broadly damaged localization. We kept them out of the selected inspector.

| Method | Structural Dice |
|---|---:|
| Previous inspector | 83.93 / 83.56% |
| Brightness threshold | 39.48 / 39.65% |
| Neural, centered training crops | 69.55 / 65.16% |
| Neural, displaced training crops | 61.66 / 65.71% |
| Neural, mixed training | 62.20 / 65.14% |
| Color, half threshold | 84.26 / 83.84% |
| Color, 1.5 times threshold | 84.48 / 84.03% |
| Selected color correction | **84.57 / 84.15%** |

The selected correction estimates the main direction of color variation among 313 healthy regions after removing brightness. It checks small or fragmented predictions whose largest piece is smaller than the typical region. If its mean color projection exceeds the healthy maximum, the inspector keeps that piece and follows connected pixels above the healthy 99th percentile nearby. The search distance comes from typical region area.

Only photos 059 and 060 changed. On 059, correct pixels rose from 935 / 895 to 1,894 / 1,878. On 060 they rose from 354 to 914 in both runs. Mean Dice per damaged photo rose from 74.72 / 73.90% to 75.59 / 74.75%. Logical and healthy predictions were unchanged. Both runs still miss four of 82 damaged photos.

We examined benchmark errors and chose the eligibility rules and percentile manually. This is retrospective evidence from two improved images. The method is statistical and uses the existing mobile inspection route. We reran that route on 341 photos per seed, checked prior counts, then verified the correction against those predictions. The other four products retain their previous anomaly counts.

## Reproduction

Pass the five roots in the order shown to reproduce training sample order. The report uses archived pixel counts. The check refits all controls and the live runner checks only the selected inspector.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bag=.artifacts/cross/screw_bag
roots=(~/Downloads/juice_bottle .artifacts/cross/breakfast_box "$bag" .artifacts/five/{pushpins,splicing_connectors})
for seed in 42 7
do
  python -B -m normal_parts.shared_outline_transfer "$seed" "$bag" "${roots[@]:0:2}" "${roots[@]:3}"
  python -B -m normal_parts.shared_outline_check "$bag" "$seed" "${roots[@]}" --verify
  python -B -m normal_parts.shared_outline_live "$bag" "$seed"
done
python -B -m normal_parts.shared_outline_report
python -B -m unittest tests.test_shared_outline
```
