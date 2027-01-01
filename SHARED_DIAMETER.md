# Completing a large rim

After the [partial rim review](SHARED_ARC.md), photo 078 still accounted for 2,502 incorrect pixels at seed 42 and 3,784 at seed 7. The detector recognized part of an oversized ring. A missing-sector model cannot explain a complete ring with an unusually large opening.

The [diameter review](normal_parts/shared_diameter.py) uses the [radial scale network](normal_parts/site_ring_scale.py). It learns from healthy brightness profiles and artificially enlarged copies. For a strong outward brightness change with an unusual scale prediction, the detector follows the brightness drop to estimate the outer edge. It uses healthy validation images to calibrate the edge and network thresholds.

Replacing every candidate sometimes shrank a better outline. We retained expansions between 1.2 and 2 times the existing area that cover more than half the prior warning. We chose the area bounds retrospectively. The method assumes a circular outline and cannot recover a completely missed object.

| Screw bag method | Structural Dice at seed 42 | Structural Dice at seed 7 |
|---|---:|---:|
| Previous | 78.02% | 75.50% |
| Replace every candidate with an existing warning | 77.81% | 75.88% |
| Expand partial outlines | 78.71% | 76.75% |

Only photo 078 changed. The new outline captured 7,017 of 7,656 defective pixels and marked 7,380 pixels in total. The previous outlines captured 5,273 and 4,208. This one example explains the entire gain. These runs share the same photos and provide no independent evidence of generalization.

## Reproduction

Set BAG to the extracted screw bag directory. Fresh fits reproduced the scale candidate records for all 341 bags per seed. The report uses archived results for preceding stages. It checks that the two true-positive counts sum to more than the annotation area plus half the old prediction area. This proves sufficient overlap for the changed photo. Live inference checks the two masks directly without annotations.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7
do
  python -B -m normal_parts.shared_diameter_check "$BAG" "$seed" --verify
  python -B -m normal_parts.shared_diameter_live "$BAG" "$seed"
done
python -B -m normal_parts.shared_diameter_report
python -B -m unittest tests.test_shared_diameter
```
