# When two compartments contain a mixture

The [patch origin model](SHARED_ORIGIN.md) often marked only fragments when two compartments contained mixed materials. It also left many smaller defects completely unmarked. Breakfast boxes had over 1.3 million incorrect structural pixels in each run, so we investigated both errors together.

The [new inspector](normal_parts/shared_blend.py) learns from simulated exchanges of material between pairs of regions. For each side it measures how much looks native and how much resembles the other side. A neural prediction above zero and the highest healthy validation score can mark both compartments when the earlier warning covers more than 5% of each. Without the coverage check, logical Dice fell to 79.38% and 76.91%.

For an empty prediction only, a separate model checks whether a small patch has unusual texture for its region. Replacing existing warnings with smaller patches also cut logical Dice below 63% in both runs. These choices were informed by benchmark results. Training and calibration used healthy images.

## Breakfast box results

Each pair shows seeds 42 and 7 on the same 275 photos. A hit requires at least one correct pixel.

| Method | Logical Dice % | Structural Dice % | Combined Dice % | Physical hits out of 90 | Healthy alarms out of 102 |
|---|---:|---:|---:|---:|---:|
| Patch origin | 81.33 / 80.19 | 52.86 / 52.17 | 75.09 / 73.82 | 33 / 34 | 1 / 1 |
| Add two-sided coverage and exchange prediction | 81.33 / 80.19 | 63.66 / 62.37 | 77.14 / 75.73 | 33 / 34 | 1 / 1 |
| Also check empty predictions for texture | 81.30 / 80.19 | 64.12 / 62.68 | 77.19 / 75.76 | 46 / 46 | 2 / 1 |

The first change improved outlines without finding additional cases. The second raised mean structural Dice per damaged photo from 19.91 / 20.31% at baseline to 28.53 / 28.53%. It added one false alarm in the first run. Both runs still missed 44 damaged boxes.

Only breakfast boxes qualified. Reusing the other four products' unchanged predictions gives pooled logical, structural and combined Dice of 85.42 / 85.21%, 55.64 / 54.90% and 82.04 / 81.61%. Ten of fifteen product targets pass. This remains a retrospective experiment with manual selection and coverage rules.

## Reproduction

Use the vision environment from the repository root. Supply all five dataset directories as positional arguments. The first command inside the loop regenerates the count archives. The second refits the current inspector and compares the ground truth size, overlap and prediction size for each eligible photo. Set blend_material=False in Inspector.learn to use the previous review.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
    python -B -m normal_parts.shared_blend_check "$seed" "$@" | gzip -9n | base64 > "shared_blend_$seed.txt"
    python -B -m normal_parts.shared_blend_live "$seed" "$@"
done
python -B -m normal_parts.shared_blend_report
```
