# Finding weak connections and displaced ends

The [housing check](SITE_HOUSING.md) left four logical connector photos with no overlap in each run. Two of those wires lost their endpoints during color segmentation. A third photo contained two wires close enough to look like a small extra housing. Some physically detached wires remained visible but ended outside a housing.

## Learning from the healthy validation set

The original color threshold found both endpoints in 58 of 60 healthy validation images. Keep the threshold for detecting supports fixed and try successively lower thresholds for the link alone. Accept the first setting that locates both endpoints in every validation image without a bridge alarm. The threshold changed from 102 to 89.25 in both runs. The largest mean width was then 11.07 pixels.

Only revisit empty predictions. Reuse the bridge model's learned relationship between appearance, support size and attachment positions. When the two outer supports surround a much shorter colored region, check whether the spanning material exceeds 1.5 times the healthy maximum mean width. For an endpoint outside its support, use the opposite end to look up the expected slot. Mark the observed and expected paths until they meet, including the expected attachment inside the housing.

The model learns correspondences from healthy images. The threshold search, rules for interpreting short regions and path construction are engineered. Test errors informed these choices.

## Connector results

Each pair gives seeds 42 and 7. Pooled scores include healthy alarms.

| Stage | Logical Dice (%) | Mean per logical photo (%) | Complete logical misses of 108 |
|---|---:|---:|---:|
| Previous | 93.83 / 93.78 | 82.21 / 82.15 | 4 / 4 |
| Recover low-contrast endpoints | 94.03 / 93.98 | 83.60 / 83.53 | 2 / 2 |
| Check excess material between outer supports | 94.09 / 94.05 | 84.42 / 84.35 | 1 / 1 |

The first change recovered logical photos 014 and 086. The second recovered 057. Photo 007 remains a complete miss. Predicting the expected attachment then recovered physical defects 025 and 030. Both runs changed only these five masks.

| Physical inspection | Previous | With attachment check |
|---|---:|---:|
| Structural Dice (%) | 86.33 / 85.67 | 86.82 / 86.16 |
| Mean per damaged photo (%) | 58.22 / 59.75 | 59.75 / 61.29 |
| Complete misses of 85 | 21 / 18 | 19 / 16 |
| Lowest structural Dice after dropping any one photo (%) | 85.47 / 84.77 | 86.00 / 85.30 |

The most influential photo was 055 in each run. The sensitivity check reuses the benchmark. It cannot establish performance on unseen data.

## Verification

A separate bridge fit and recalibration reproduced all three variants on all 312 connector photos for each seed using the previous masks as inputs. No healthy validation photo triggered a warning. The existing healthy test alarm remained. The five-product replay passed 13 of 15 pooled targets, with 12 complete logical misses of 561 and 76 or 77 complete physical misses of 432. The latest full pipeline still needs a fresh run and independent blind evaluation.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --attachments
python -m unittest tests.test_site_attachment tests.test_site_housing
```
