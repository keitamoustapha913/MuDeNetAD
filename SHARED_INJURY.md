# Learning several kinds of surface damage on individual items

After the [continuity experiment](SHARED_CONTINUITY.md), breakfast boxes accounted for 32 / 35 complete misses among 90 damaged boxes. Many small cuts and pits barely change the color distribution of the whole compartment. A closer view can reveal them, but a normal stem can resemble a hole.

## What the network practices

The [item discovery procedure](ITEM_DETAIL.md) looks for recurring groups with enough resolution for 96 × 96 crops. Only breakfast boxes qualified. The procedure found three items in each of 351 healthy training boxes, giving 1,053 training crops. The detector receives no product names or supplied coordinates.

A single convolutional network practices four existing exercises in random order. They create sloping depressions, rounded dents, patches of lost surface texture and curved splits. Each training batch includes clean examples. We average the predictions from four rotations of each crop and map the strongest connected warning back into the original image. Existing warnings take precedence.

We use 62 healthy validation boxes to set the alert threshold at their highest response. Then we simulate one edit on each of the 186 validation items. We try ten ways to grow the predicted outline from its strongest point and select the best average simulated Dice. Both runs selected a drop of four score units from the local peak.

## Breakfast box results

Each pair shows seeds 42 and 7. A hit means some predicted pixels overlap the actual damage.

| Method | Hits of 90 | Mean structural Dice per damaged box | Pooled structural Dice |
|---|---:|---:|---:|
| Previous | 58 / 55 | 44.957 / 42.144% | 87.657 / 86.841% |
| Maximum over training and validation | 58 / 55 | 44.957 / 42.144% | 87.657 / 86.841% |
| Validation maximum and fixed drop of three | 60 / 60 | 45.814 / 44.462% | 87.681 / 86.926% |
| Validation maximum and learned outline | 60 / 60 | 46.054 / 44.858% | 87.685 / 86.946% |

The first run recovered photos 044 and 047. The second recovered 013, 044, 053, 059 and 067. Only 044 was recovered by both. No additional healthy test alarms occurred. On 047 the calibrated outline covered 703 of 2,391 annotated pixels, up from 273 with the fixed setting.

On a second set of simulated edits to the same items, the selected setting scored 67.64 / 68.79% versus 67.02 / 68.88% for the fixed setting. The learned outline did slightly worse on the second seed in this simulation. Three healthy training boxes exceeded the validation limit in each fit.

The cutoff is sensitive to which healthy photos supply calibration. The validation maxima were 0.778 / 0.542 while the training maxima were 1.550 / 2.185. Using the higher thresholds removed the gains. The benchmark informed this development. The simulation families, crop eligibility and peak selection remain engineered.

## Reproduce

The report reads saved counts. Supply the breakfast box root to regenerate them. The check refits this stage across five products and evaluates fresh simulated edits. The optional live runner refits the full stack separately.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.shared_injury_report
for seed in 42 7
do
  python -B -m normal_parts.shared_injury_check "$seed" "${roots[@]}"
  python -B -m normal_parts.shared_injury_live .artifacts/cross/breakfast_box "$seed"
done
python -B -m unittest tests.test_shared_injury
```
