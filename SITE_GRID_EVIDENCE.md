# Separating glare from component warnings

After [checking component size](SITE_RING_SCALE.md), some of the largest remaining errors were broad predictions on reflections. On logical bag 101 in the first run, the coarse grid network highlighted 12,720 pixels without touching the marked defect. A later check added 528 pixels, 452 of them correct. Combining both predictions hid the value of the second check.

## Keep the evidence separate

For collections with a learned mobile inventory and exterior model, compare the original grid mask with the intermediate patch mask and the current prediction. Skip inventory-wide intermediate warnings and later ring replacements. If the patch prediction retained the entire grid warning, remove the grid contribution from the current mask. Keep pixels supported by the learned color rarity check and by the neural exterior classifier inside the enclosure.

Some tears extend well beyond the coarse warning. Estimate the convex hull of the main interior detected by the exterior network. Within that outline, find connected patches of exposed background. Require a confident core covering more than a third of the patch or reaching more than three learned component radii inside. Require more core pixels than the largest qualifying healthy validation patch and the square of the learned radius. Add these openings, including on previously blank predictions.

## Screw-bag replay

Pairs give seeds 42 and 7. Pooled scores include healthy alarms.

| Variant | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Complete physical misses of 82 | Healthy alarms of 122 |
|---|---:|---:|---:|---:|---:|
| Previous | 93.32 / 93.09 | 34.12 / 30.99 | 91.94 / 91.53 | 35 / 34 | 16 / 20 |
| Remove coarse warnings and preserve rare colors | 93.63 / 93.59 | 44.67 / 43.64 | 92.74 / 92.71 | 37 / 38 | 12 / 13 |
| Preserve exposed background within the warning | 93.62 / 93.58 | 45.21 / 45.45 | 92.74 / 92.72 | 36 / 34 | 13 / 14 |
| Also search the full enclosure for openings | 93.62 / 93.58 | 49.39 / 49.26 | 92.79 / 92.77 | 32 / 32 | 13 / 14 |

On healthy and physically damaged bags, false positives fell by 94,987 and 142,817 pixels. Correctly highlighted pixels increased by 7,445 and 6,225. Mean Dice per damaged bag rose to 34.06% and 35.51%. Structural examples 001 and 004 got worse in both runs, as did 007 in the second. No previous overlap was lost entirely. Logical misses stayed at seven and six.

## Verification scope

We refit the shared grid predictor using healthy samples from the other four collections, recalibrated on healthy bags and checked the 51 nonempty grid predictions against archived areas and overlap counts. We compared the new direct outputs with a separate replay of local filtering and opening masks across 341 bags in both runs, then recounted the final pixels. Earlier stages used cached masks. The other four collections retain their archived counts.

Five-product logical, structural and combined Dice reached 90.00%, 79.16% and 89.07% in run one and 89.73%, 78.70% and 88.77% in run two. Complete physical misses fell to 167 and 170 of 432. These comparisons are retrospective. The choice of geometry and thresholds remains manual, and independent testing is still needed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --grid-evidence
python -m unittest tests.test_site_grid_evidence
```
