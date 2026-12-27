# Where should a missing part have been?

Screw bags contributed 5.53 and 4.27 million wrong logical pixels in the two [previous standalone runs](CONSTELLATION.md), the largest contribution both times. A missing object can occupy many positions in a bag. A shortened object gives us a much better clue because we can see where it points.

## Learning from normal bags

We reuse the previously discovered moving motifs. Only screw bags passed that discovery test across the five collections. The new stage estimates a rectangular region from strong changes in the average training image outside the usual motif positions. It subtracts visible bright material from the region to approximate available space.

After masking the recurring motifs, we rank remaining shapes by area. The first attempt selected three shapes because reflections sometimes produced a large third region. Its area varied from 145 to 1,164 pixels between the 25th and 75th percentiles, more variation than its median of 464 pixels. Requiring stable area ranks before the largest relative drop gave two recurring shapes. Their median sorted lengths were 114.46 and 165.92 pixels. These measurements came from 360 normal photos.

A small neural network learns to distinguish those high-ranking shapes from other fragments using brightness and shape measurements. The labels come from the ranking and can be wrong. For a broad warning, we keep the free-space estimate if the compact inventory already signals a shortage or a confident type change. Otherwise, when enough residual shapes are present, we first match intact lengths. For shorter shapes we extend the narrower end toward its expected length. Similar observations share possible endpoints. The rectangular support, contrast assumptions, matching rules and extension procedure remain engineered.

## Comparison

| Screw-bag logical Dice | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous standalone inspector | 61.38% | 67.97% |
| Learned boundary | 75.55% | 83.12% |
| Exclude visible material | 76.28% | 83.74% |
| Extend by area rank alone | 77.35% | 77.68% |
| Neural filtering, sorted lengths | 85.75% | 85.89% |
| Neural filtering, match intact lengths first | 85.78% | 85.90% |

The new stage reconsidered 59 and 52 broad masks. Refitting twice reproduced all shared candidate counts exactly. Mean logical Dice per bag rose from 26.72% to 35.58% and from 27.21% to 33.21%. Complete logical misses increased from 66 to 67 in the first run when the new outline missed photo 107. The second stayed at 73. Bag structural Dice stayed at 6.98% and declined from 5.67% to 5.27% respectively. Large missing-part masks still dominate pooled scores.

| Five products | Logical Dice | Structural Dice | Combined Dice | Mean logical Dice per photo |
|---|---:|---:|---:|---:|
| 42 before | 57.84% | 8.64% | 54.52% | 31.53% |
| 42 matched | 65.62% | 8.64% | 61.67% | 33.69% |
| 7 before | 60.57% | 7.74% | 55.59% | 32.00% |
| 7 matched | 66.67% | 7.69% | 61.09% | 33.46% |

This replay retains earlier predictions for all ineligible photos. Earlier test failures informed development. The hybrid results remain separate.

## Reproduction

The first command reads saved counts. The last two commands refit the eligible collection and regenerate the archive.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.motif_space_results
python -m unittest tests.test_motif_space tests.test_constellation tests.test_learned_spread tests.test_motif_presence tests.test_object_partition tests.test_object_quantity
out=$(mktemp -d)
python -m normal_parts.motif_space_check .artifacts/cross/screw_bag "$out"
python -m normal_parts.motif_space_results "$out"
```
