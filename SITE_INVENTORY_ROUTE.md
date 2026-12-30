# Choosing when to count parts

The [regional detector](SITE_MOVING_MEMBERS.md) missed 6,884,043 logical defect pixels on screw bags at seed 42. Of these, 6,534,795 came from photos with empty predictions. Refining outlines alone cannot fix those misses. Parts can move freely in these bags, so we tested whether their counts and identities could provide a stronger signal.

The [inventory checks](SITE_PAIR_IDENTITY.md) use healthy examples to assess whether repeated shapes, lengths and counts are reliable. Only screw bags qualified. The selection criteria are engineered. They use no product name or supplied coordinates. We choose the predictions before loading the reference masks for scoring.

## Replay across 1,568 photographs

Pairs show seeds 42 and 7 on the same benchmark. The four rows follow the output order. A logical hit requires at least one correct pixel.

| Prediction policy | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Logical hits / 561 | Healthy alarms / 575 |
|---|---:|---:|---:|---:|---:|
| Regional only | 39.818 / 40.565 | 25.793 / 28.368 | 38.589 / 39.171 | 232 / 228 | 55 / 49 |
| Inventory wherever qualified | 61.338 / 61.420 | 26.441 / 28.597 | 57.401 / 57.237 | 342 / 331 | 55 / 49 |
| Inventory only on empty regional predictions | 60.047 / 60.263 | 25.070 / 27.387 | 55.796 / 55.839 | 341 / 329 | 59 / 52 |
| Regional fallback on empty inventory predictions | 61.260 / 61.362 | 25.707 / 27.972 | 57.110 / 57.023 | 342 / 331 | 59 / 52 |

Switching the whole qualifying collection raised mean logical Dice per defective photo from 21.215 / 21.495% to 36.840 / 35.881%. All gains came from screw bags. The other four collections retained their regional predictions. These retrospective results remain below target and separate from the hybrid benchmark. Breakfast boxes had the most excess logical pixels at seed 42 (4,624,966), suggesting a need to narrow overly broad predictions.

## Reproduce from the image directories

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -u -m normal_parts.site_inventory_route ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{splicing_connectors,pushpins}
```
