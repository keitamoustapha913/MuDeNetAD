# Finding small breaks along a moving connection

In the [previous review](SHARED_PERIOD.md) the inspector missed every damaged pixel in 37 / 43 of 85 connector photos. A small nick or dark mark can leave the color of the connection, the position of its ends and its average thickness almost unchanged. A model that checks those properties can accept a visibly damaged connection.

## What changed

The [line review](normal_parts/shared_line.py) reuses the two supports, orientation, color threshold and typical thickness learned by the [span model](SHARED_SPAN.md). It follows the colored material between the supports, interpolates across gaps and samples a narrow strip centered on that path. This puts a curved connection into a common frame without specifying its location.

We retrain the existing [StripNet](normal_parts/strip.py) on healthy strips. The network sees each cross-section's difference from the median profile, the profile itself and the relative distance to the ends. During training we change the brightness, color and texture of random elliptical regions and ask the network to outline the changes. Healthy training and validation strips set separate maximum responses by distance from the ends.

Only empty predictions can change. A neural response above the corresponding limit starts a warning. We follow the connected region of positive responses back into the original image. The expanded outline grows by half the sampling radius, rounded down. The width check rejects strips where the average amount of colored material or median vertical extent exceeds the maximum healthy average thickness. This helps avoid tracing the empty space between parallel paths.

## Results

Pairs show seeds 42 and 7. A hit means at least one correct pixel. All variants below use expanded outlines. Healthy false alarms count toward pooled Dice.

| Connector check | Structural Dice | Mean per damaged photo | Hits of 85 | Healthy alarms of 119 |
|---|---:|---:|---:|---:|
| Previous | 78.90 / 77.84% | 40.69 / 36.20% | 48 / 42 | 0 / 0 |
| Anywhere | 79.26 / 78.27% | 55.70 / 51.79% | 68 / 63 | 4 / 3 |
| Width check | 79.38 / 78.39% | 54.67 / 50.74% | 66 / 61 | 3 / 3 |
| Also exclude ends | 79.35 / 78.36% | 54.00 / 49.99% | 64 / 59 | 1 / 1 |
| **Also require evidence in the central half** | **79.36 / 78.44%** | **54.18 / 50.15%** | **64 / 59** | **1 / 0** |
| Require exact center | 79.34 / 78.35% | 51.02 / 47.22% | 61 / 56 | 0 / 0 |

We chose the central half to retain three more hits per run at the cost of one false alarm on healthy photo 095 in the first run. A warning must start at least one sampled strip width from either end. The outline can extend beyond this boundary. The five additional logical hits in both runs were photos 002 through 005 and 011. Photo 002 has a visible break, so the hit alone cannot demonstrate learned logical reasoning.

The recovered defects are small. Pooled structural Dice rose by less than one percentage point in both runs. Large errors on 017, 023 and 074 remain because the earlier inspector already produced masks there. Across all five products the [updated totals](FIVE_PRODUCT_PROGRESS.md) still pass 12 of 15 targets. We reused the previous counts outside the span route. The strip geometry, calibration policy and selection among controls are engineered choices informed by benchmark feedback. Blind generalization remains untested.

## Reproduction

Run from the repository root with the vision environment active. Set ROOT to the extracted connector directory. The check fits on good photos and scores every proposed mask after inference. The live command refits the entire inspector and checks the predicted and overlapping pixel counts on every photo against the archived results.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
set -o pipefail
for seed in 42 7
do
  python -B -m normal_parts.shared_line_check "$ROOT" "$seed" | gzip -9n | base64 | cmp - "shared_line_$seed.txt"
  python -B -m normal_parts.shared_line_live "$ROOT" "$seed"
done
python -B -m normal_parts.shared_line_report
python -B -m unittest tests.test_shared_line
```
