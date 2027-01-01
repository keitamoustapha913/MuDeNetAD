# Can visible regions predict a hidden one?

The [stroke detector](SHARED_STROKES.md) learned a narrow family of shapes. This experiment asks a broader question. When a region is hidden, which other parts of the photograph help us predict what should be there?

The [model](normal_parts/shared_context_tiles.py) divides a 32 by 32 grid of color and texture measurements into 16 tiles. For each tile, it predicts all 64 cells using healthy references selected from the other 15 tiles. The target's own distance has exactly zero weight. Tests change the hidden measurements and check that their prediction stays fixed.

We compare three ways of blending the first 96 healthy training photos per collection.

- **Position** averages the same tile in all references.
- **Uniform** favors photos that look similar elsewhere, weighting all visible tiles equally after normalizing for their usual variation.
- **Learned** gives a small network the normal variation of each tile pair and the correlation between their pairwise distances across healthy photos. It learns how much each visible tile should influence reference selection. In each step, 16 healthy queries are predicted from the other 80 photos. One network per seed learns across all five collections.

## Healthy prediction error

Lower is better. These are mean squared errors on healthy validation images. Seeds 42 and 7 share the same controls.

| Product | Position | Uniform | Learned 42 / 7 |
|---|---:|---:|---:|
| Juice bottle | .037542 | .011090 | .010334 / .010346 |
| Breakfast box | .042880 | .034943 | .033505 / .033509 |
| Screw bag | .048156 | .042980 | .039265 / .039304 |
| Pushpins | .087383 | .078914 | .078615 / .078753 |
| Splicing connectors | .091365 | .064744 | .053350 / .053347 |

The network lowered prediction error on every collection. On connectors the reduction relative to uniform weighting was about 18%. On pushpins it was under 0.4%. Healthy prediction error alone does not measure localization.

## What happens on defects?

We divide squared errors by typical healthy validation error plus .001 per feature. We highlight cells above the healthy 99th percentile only if their summed excess exceeds the maximum healthy sum. In the held version each healthy calibration photo is excluded from its own estimate of typical error. Test photos always use all healthy validation examples.

| Product | Held logical Dice, position | Uniform | Learned 42 / 7 |
|---|---:|---:|---:|
| Juice bottle | 18.126% | 40.113% | 38.843 / 38.748% |
| Breakfast box | 51.155% | 53.331% | 53.553 / 53.527% |
| Screw bag | 0.179% | 0.314% | 0.191 / 0.191% |
| Pushpins | 0.004% | 1.211% | 0.073 / 0.073% |
| Splicing connectors | 3.715% | 3.081% | 4.562 / 4.553% |

Across 575 healthy test images the learned model triggered 131 / 130 alarms when calibration photos contributed to their own scaling. Holding each out reduced this to 9 / 8. The stricter alarm also reduced logical hits from 199 / 198 to 115 / 115 of 561, and physical hits from 108 / 108 to 32 / 33 of 432. A hit requires just one correctly highlighted pixel.

The fixed grid still mixes components and background. A freely moving part can change tiles on a healthy product. The next comparison should group observations by learned appearance before predicting their relationships. This standalone study leaves the hybrid inspector unchanged. Both seeds saw all five product types in training. Development used benchmark feedback.

## Reproduction

The [report](shared_context_tiles_held.txt) records seed, product, predictor, calibration, healthy error, logical Dice and hits, structural Dice and hits, combined Dice, healthy alarms and mean within-image pixel AUROC for logical and physical defects. Dice and AUROC are percentages.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_context_tiles verify \
  ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
  .artifacts/five/pushpins .artifacts/five/splicing_connectors
```
