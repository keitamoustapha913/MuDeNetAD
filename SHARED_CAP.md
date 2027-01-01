# Recognizing changes to the wider end of a part

After the [shortened component review](SHARED_STUB.md), bag 026 had a warning extending well beyond the damaged end. Bag 035 had no overlap at seed 42 and only 378 correctly marked pixels at seed 7. Both parts had a length close to a normal group. We investigated the surface of the wider end separately.

The [new review](normal_parts/shared_cap.py) aligns each part using its long axis and samples a crop at the wider end. It scales that crop with the learned size of repeated components. We collected 706 crops from 360 healthy training photos. The [surface model](normal_parts/site_end_surface.py) learns to recognize simulated changes in color and texture. A second score measures the distance to the nearest healthy patch. Both scores must exceed their respective healthy validation maxima on the same end.

Large color changes also triggered this check on 043 and 073. Replacing those warnings with a full end outline reduced Dice. The selected rule requires the difference between the highest and lowest mean color channels to stay below or equal to the healthy training median. It preserves prior warnings larger than twice the proposed area. The crop geometry, color filter and padding were selected retrospectively. Replacing a prior warning can still lose an unrelated defect.

## Results on 341 bags per run

| Method | Structural Dice at seed 42 | Structural Dice at seed 7 |
|---|---:|---:|
| Previous | 81.62% | 80.38% |
| Neural score only | 68.90% | 80.02% |
| Agreement without color filter | 81.43% | 80.02% |
| Nearest patches with color filter | 82.55% | 81.15% |
| Selected agreement with color filter | 82.55% | 81.15% |

The neural score alone raised healthy alarms from three to twelve in the first run. Nearest patches with the color filter reproduced every selected count. This comparison provides no evidence of an incremental neural benefit.

The selected rule changed only two photos. It covered 1,294 of 1,416 defective pixels on 026 and 1,418 of 1,545 on 035. Both runs found some damage on 74 of 82 damaged bags. Mean structural Dice per damaged photo reached 70.39 / 69.30%. Logical and healthy predictions were unchanged.

## Reproduction

Set BAG to the extracted screw bag directory. Fresh fits reproduced the proposals on all 341 bags per seed. The report retains the earlier results on the four other products.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7
do
  python -B -m normal_parts.shared_cap_check "$BAG" "$seed" --verify
  python -B -m normal_parts.shared_cap_live "$BAG" "$seed"
done
python -B -m normal_parts.shared_cap_report
python -B -m unittest tests.test_shared_cap
```
