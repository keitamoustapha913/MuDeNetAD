# Where should a missing component be?

The [position map](SITE_ROLE_MAP.md) improved three boxes with too many fruits of one type. It still left large parts of several empty spaces unmarked. In box 069 the earlier warning covered only 14,876 of 38,425 annotated pixels in the first run. A missing component can leave an entire position empty even if a typical item fills only part of it.

## Learning on healthy groups

Only breakfast boxes supplied an eligible position map across the five products. The new stage uses the same procedure wherever one exists. It takes the learned component count and role assignments from that map. No fruit names or manually supplied locations enter training.

We order the detected centers by their learned positions. Each of 345 complete healthy training groups contributes its offsets from the average position, measured in units of the learned radius. We randomly hide centers and supply both the visible offsets and visibility flags. Linear and neural regressors predict the missing offsets. Training error is measured only on hidden entries. The neural network uses two hidden layers of 48 units.

For each of 62 complete healthy validation groups we tried all six patterns in which at least one of the three positions is hidden and one remains visible. We averaged Euclidean distance across hidden centers within each pattern and gave each pattern equal weight. The reference is the center detector's output before hiding. This measures layout prediction with intact images, separate from detecting a real absence.

| Hidden center error in pixels | Seed 42 | Seed 7 |
|---|---:|---:|
| Typical position | 27.12 | 27.11 |
| Linear prediction | 15.02 | 15.73 |
| Neural prediction | **14.39** | **15.37** |

## Distinguishing an empty space from a missed detection

For each learned position we measure the fraction of pixels below the [healthy surface cutoff](SITE_EXPOSURE.md). A vacancy requires a missing center and coverage below the smallest healthy training or validation fraction in every unoccupied position. Repeated assignments, centers outside the learned region and excess counts leave the prediction unchanged.

| Photos triggering each check | Healthy, of 102 | Logical, of 83 | Structural, of 90 |
|---|---:|---:|---:|
| Too few centers | 0 / 0 | 8 / 8 | 1 / 1 |
| Low coverage somewhere | 3 / 4 | 8 / 8 | 1 / 2 |
| Both checks on the missing positions | 0 / 0 | 8 / 8 | 0 / 0 |

One damaged item in box 050 lost its center detection. Its position was still about 72% occupied in the first run. The coverage check kept the earlier local warning intact.

## Drawing the empty area

The first comparison marks uncovered pixels assigned to missing positions by the original position network. The other three use the actual visible centers and fill the remaining positions with their averages, linear predictions or neural predictions. If all components are missing we use the average layout. We assign each pixel to the closest center and retain exposed pixels belonging to a missing center.

These alternatives replace earlier predictions inside the expanded position map when both checks pass. Existing alerts farther away are preserved. A simultaneous second defect inside the same area could be erased. The coverage rule, nearest-center partition and replacement decision are engineered.

## Five-product replay

We evaluated the vacancy rule on every test box with both starts. We kept preceding results on ineligible collections. On the eight changed boxes we reconstructed the incoming masks from the earlier compartment region and [assortment check](SITE_ASSORTMENT.md). All areas and intersections matched the preceding counts. Matching counts cannot guarantee identical pixel locations. The live evaluator consumes the preceding masks directly.

| Box | Earlier logical Dice, 42 / 7 | Neural completion, 42 / 7 |
|---|---:|---:|
| 058 | 73.07% / 72.85% | 93.79% / 93.35% |
| 059 | 78.25% / 77.43% | 89.48% / 88.45% |
| 060 | 70.70% / 71.02% | 90.67% / 90.67% |
| 061 | 77.27% / 73.93% | 94.01% / 93.40% |
| 062 | 83.32% / 82.92% | 91.06% / 90.70% |
| 065 | 92.00% / 92.00% | 97.53% / 97.33% |
| 067 | 91.18% / 91.18% | 96.62% / 96.50% |
| 069 | 55.26% / 58.07% | 93.80% / 94.18% |

| Position estimate | Box pooled logical Dice | Mean logical Dice per box |
|---|---:|---:|
| Previous | 87.89% / 87.84% | 84.15% / 84.01% |
| Original learned partition | 88.73% / 88.68% | 85.52% / 85.37% |
| Visible plus average | **88.83% / 88.78%** | **85.68% / 85.53%** |
| Visible plus linear | 88.83% / 88.78% | 85.68% / 85.52% |
| Visible plus neural | 88.82% / 88.77% | 85.67% / 85.52% |

The neural model best predicted hidden centers. Average positions gave slightly better pooled overlap on the real photos. Most of the gain came from identifying and outlining the empty position. The annotated extent of a gap need not coincide with the footprint of a hidden item.

With neural completion, pooled logical Dice across all five collections was 91.41% and 91.39%. Pooled combined Dice reached 91.01% and 90.98%. Mean Dice across 993 defective photos reached 80.19% and 79.92%. Healthy and structural predictions were unchanged. All 15 pooled goals still pass. These are retrospective results informed by benchmark errors. A fresh complete run and blind evaluation remain open.

## Reproduction

```bash
python -m normal_parts.site_missing_role_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS"
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --missing-role
python -m unittest tests.test_site_missing_role tests.test_site_role_map tests.test_site_interior tests.test_site_assortment tests.test_peak_set
```

Expected SHA-256 digests of the sorted JSON count dictionaries for `missing_neural`, using the [exposure verification](SITE_EXPOSURE.md#fresh-five-product-verification) convention.

| Seed | Replay digest |
|---|---|
| 42 | `31ad4ee2dd01b79a465b5a9226a514b56975fd414de8f617bf57ecde30adb4af` |
| 7 | `ffd3c158daad136cd9e58a047191f41add2b7d3d36bc26a42964d5edcb783960` |
