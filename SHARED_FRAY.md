# Following a tear beyond its darkest pixels

The [previous detector](SHARED_CAP.md) covered 3,183 of 4,156 annotated pixels on bag 007 at seed 42 and only 832 at seed 7. A tear can expose dark background while leaving rough, brighter material along the edge. We tested whether learning to follow that material would recover a more consistent outline.

The [packaging review](normal_parts/shared_fray.py) estimates the enclosure from its visible outline. It measures the background brightness near the image border in healthy training photos and looks for connected dark areas inside the enclosure. The general depth limit comes from healthy validation images. Areas near two adjacent sides use a separate maximum learned on training images. The shared depth limit alone missed the torn corner.

The [edge classifier](normal_parts/site_ragged_edge.py) learns from healthy crops edited with simulated ragged boundaries. It follows connected rough edges starting from a five-pixel expansion of the dark area. We retain the result only when the detected intrusion exceeds 1.5 times its depth limit and the proposed area is between one and six times the previous warning. These are retrospective decision rules. The 1.5 threshold protected 005 from excessive expansion but also excluded a possible improvement on 004. Area checks alone cannot guarantee that the two warnings refer to the same defect.

## Results on 341 bags per run

| Search around the initial area | Structural Dice at seed 42 | Structural Dice at seed 7 |
|---|---:|---:|
| Previous | 82.55% | 81.15% |
| Initial expansion only | 82.52% | 81.94% |
| Edge model, width 16 | 82.81% | 82.23% |
| Edge model, width 32 | 82.92% | 82.35% |
| Edge model, width 64 | 83.00% | 82.44% |

Only 000, 003 and 007 changed. On 007 the new outlines captured 3,888 and 3,915 defective pixels. False positives on that image increased from 513 and zero to 763 and 766. The Dice score improved on all three photos at both seeds. Mean structural Dice per damaged photo reached 70.78 / 70.29%. Eight damaged bags still have no overlap in each run.

## Reproduction

Set BAG to the extracted screw bag directory. Fresh fits of the new stage reproduced all 341 candidate records at both seeds. The preceding end surface pipeline also reproduced all 341 final counts at each seed in a live refit. The report reuses the other four products' earlier results.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7
do
  python -B -m normal_parts.shared_fray_check "$BAG" "$seed" --verify
  python -B -m normal_parts.shared_fray_live "$BAG" "$seed"
done
python -B -m normal_parts.shared_fray_report
python -B -m unittest tests.test_shared_fray
```
