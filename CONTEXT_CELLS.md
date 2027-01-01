# Comparing each visible part with its peers

The [whole-image detector](CONTEXT_REGION.md) warned on 37 and 43 healthy pushpin photos when scoring connected regions. Adjusting global color and increasing the calibration set did not reliably remove these errors. We tested whether aligning measurements to individual parts helps.

## From photographs to cells

We reused the [lattice search](normal_parts/grid_instances.py) on the mean of healthy training images at 320 pixels on the long edge. It found six vertical and four horizontal dividers, making 15 cells. We estimate the color spread threshold with Otsu's method on every eighth training photo. It selected a difference of 90 between the highest and lowest color channels.

All 5,580 training cells and 1,035 validation cells had enough colored pixels to estimate a center. We mark the entire cell when this evidence is missing. This rule alone touched 47 logical photos and scored 88.20% pooled logical Dice, but only 48.42% mean logical Dice. Five completely empty examples have unusually large annotations.

For visible items we center a 57-pixel square on the colored region. The rotation comparison also aligns its principal axis and chooses a direction from brightness on either side. The orientation heuristic and lattice remain engineered. At every aligned location we estimate normal brightness and color spread across the training crops. A network learns to distinguish intact measurements from noisy or substituted measurements using the local reference. A control simply measures the larger standardized deviation. We calibrate the [region rule](CONTEXT_REGION.md) on healthy validation cells and map selected pixels back through the inverse transformation. A vacancy warning takes priority for that photo.

## Results across 310 development photos

Pairs are seeds 42 and 7. The detector is separate from the [hybrid results](FIVE_PRODUCT_PROGRESS.md).

| Comparison with vacancy warnings | Logical Dice | Structural Dice | Mean structural Dice per photo | Healthy alarms |
|---|---:|---:|---:|---:|
| Center only, statistical control | 90.96% | 35.86% | 11.50% | 0 |
| Center only, neural | 90.85 / 90.83% | 37.67 / 39.16% | 12.83 / 12.81% | 0 / 0 |
| Center and rotate, neural | 91.15 / 91.12% | 23.17 / 24.47% | 6.50 / 7.06% | 5 / 5 |
| Rotate using largest connected patch, neural | 90.30 / 90.25% | 32.15 / 32.04% | 12.07 / 11.64% | 0 / 0 |

All five healthy rotation warnings included a small distant colored fragment that could change the principal axis. In healthy photo 005 one cell had a 164-pixel main patch and an eight-pixel fragment. Isolating the main patch recovered physical overlap but reduced logical coverage from 78 to 69 of 91. Some second patches were complete objects. This correction was developed after reviewing test failures.

Centering without rotation gave the strongest pooled physical score. It touched only 18 of 81 damaged photos. Pooled combined Dice reached 90.20 / 90.18%. These comparisons do not establish transfer to new products. The performance improvement over the whole-image model includes changes in resolution, features and training. The statistical control isolates the contribution of the neural scorer within the new setup.

## Reproduce

Use the [local environment](LIVE_INVENTORY.md). The audit prints alignment, rotation flag and seed, decision rule, logical and structural overlap counts, healthy alarms, pooled logical Dice, pooled and mean structural Dice, pooled combined Dice and mean logical Dice. The occupied suffix includes vacancy warnings.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m context_cells_check .artifacts/five/pushpins | cmp - context_cells_results.txt
python -B -m context_cells_check .artifacts/five/pushpins --isolate | cmp - context_cells_isolated.txt
python -B -m context_cells_audit
python -B -m unittest tests.test_context_cells
```
