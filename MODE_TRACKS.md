# Where should a missing label appear?

The [standalone inspector](INGREDIENT.md) produced 2.61 million and 1.68 million false-positive pixels on logical bottle photos at two training starts. A missing label sometimes triggered a warning across most of the bottle. Other missing labels went undetected.

## Learning which parts move

We revisit the normal collections where [two regions independently predicted the product variant](MODE_ISLANDS.md). Only bottles qualified. After alignment we find enclosed patches surrounded by pixels whose color changes between variants. The algorithm discovered two patches without supplied coordinates. It repeatedly matches and averages local detail in normal training photos to learn a template for each.

| Discovered patch | Width × height | Maximum horizontal movement | Maximum vertical movement |
|---|---:|---:|---:|
| Upper | 109 × 101 | 10 pixels | 23 pixels |
| Lower | 110 × 53 | 11 pixels | 20 pixels |

A faint reflection can resemble a template after contrast normalization. We also measure how strongly the actual detail projects onto the template. Both lower limits come from normal training and validation examples.

If the nearby match is weak, we search the whole image. A strong match outside the usual range indicates displacement. We mark the expected area and the observed patch. When no strong match is found elsewhere, we test whether the patch is missing. The expected area expands the patch on each side by its measured movement. We compare this with no expansion and with 1.5 times the movement.

## Checking whether a weak match means a missing part

We train one small neural classifier per patch. It distinguishes samples from the normal patch location from same-sized samples elsewhere within the surrounding region. The network sees color crops reduced to 12 by 12 pixels. A separate control compares mean color with the normal patch mean. Each score is calibrated on normal validation images. These checks apply only to suspected absences. Strong matches in unexpected places retain their displacement warnings.

## Comparing decisions

| Bottle logical Dice | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous standalone model | 53.59% | 54.84% |
| Missing only | 65.53% | 64.77% |
| Displaced only | 58.70% | 61.15% |
| Both, fixed patch size | 65.36% | 64.91% |
| Both, learned range | 71.19% | 70.70% |
| Both, 1.5 times learned range | 69.19% | 69.80% |
| Require neural confirmation of every absence | 67.60% | 67.75% |
| Require color confirmation of every absence | 69.61% | 69.21% |
| Require a clear absence | 72.20% | 71.70% |

The selected rule requires the nearby correlation or projection strength to be below 75% of its normal minimum before reporting absence. The displacement check retains its original thresholds. This recovered some overlap on all 36 missing-label photos in each run and added no alarms on good photos. Requiring neural confirmation for every absence suppressed 12 of these warnings. Allowing either neural or color evidence to confirm borderline absences produced exactly the same per-photo counts as the stricter template rule alone. Inference therefore skips both additional classifiers. The selected check is a template method with manually chosen thresholds.

## Five-product standalone replay

| Seed | Logical Dice | Structural Dice | Combined Dice | Logical misses | Good alarms |
|---|---:|---:|---:|---:|---:|
| 42 before | 73.65% | 41.79% | 69.87% | 183 | 2 |
| 42 selected | 76.97% | 42.73% | 72.85% | 160 | 2 |
| 7 before | 75.50% | 37.89% | 70.92% | 189 | 4 |
| 7 selected | 78.05% | 38.50% | 73.23% | 169 | 4 |

Bottle logical misses fell from 52 to 29 and from 46 to 26. Mean logical Dice per bottle rose from 34.87% to 59.41% and from 34.95% to 60.45%. The looser template check recovered four more logical photos in each run but added a good-photo alarm and reduced pooled logical Dice. Broad masks remain a problem. On physically damaged bottle 027 the selected check covered 18,963 pixels with only 303 correct.

Both starts rediscovered the same patches, and repeated fits reproduced the shared controls on all 330 bottle photos. Prior stages and other products were replayed. The benchmark informed the choice of thresholds. Blind performance remains unknown. The hybrid results are separate.

## Reproduction

The first command reads saved counts. The last two commands refit the eligible collection and regenerate the archive.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.mode_tracks_results
python -m unittest tests.test_mode_tracks tests.test_mode_islands
out=$(mktemp -d)
python -m normal_parts.mode_tracks_check ~/Downloads/juice_bottle "$out"
python -m normal_parts.mode_tracks_results "$out"
```
