# Does one movable part predict the length of another?

The [standalone detector](SITE_STATIONARY_REVIEW.md) missed 86 and 84 of 137 logical screw-bag defects. It checked the mix of compact components but had no way to tell whether both screws were the same length. This experiment adds a learned relationship between two measured lengths to the mobile branch.

## Learning from good photos

Only bags passed the existing mobile inventory check. We reused the [dense detector](EXTENT_DENSE.md) to search for recurring lengths. Two modes at 115 and 171 pixels gave 166 good training photographs with clear evidence for both endpoints. These examples train networks to locate parts, measure their lengths and estimate the amount of material.

We use 60 healthy validation photos as calibration data, including fitting the small partner network. They are not an independent evaluation set. The model sees each pair in both orders. It learns to predict one endpoint from the other using a robust regression loss. If one measured length is unfamiliar, it cannot supply evidence against its partner. When both lengths are unfamiliar the regression check abstains. When two identical lengths are present, either could be wrong, so both can receive an outline.

The assignment control matches the observations to two typical lengths. The nearest control uses the typical length opposite the closest match to the partner. All methods use the same third-candidate check for extras. The optional missing-part alarm requires both a weak second detection and unusually little material relative to healthy calibration photos. It marks the learned mobile region, which can create a very large error on a damaged bag.

## Does pairing matter?

We split the archived healthy measurements into five folds, keeping both directions of each photo together. The shuffled control randomly regroups individual measurements only in the fitting folds. The underlying endpoint extractor remains fixed. Error is the mean absolute distance in aligned sampling bins, where the normal endpoints are near 57 and 85.

| Predictor | Seed 42 | Seed 7 |
|---|---:|---:|
| Regression with shuffled pairs | 15.55 | 12.89 |
| Regression with real pairs | 4.87 | 3.99 |
| Nearest typical partner | 4.37 | 3.74 |

The pair relationship is informative. The simpler nearest rule was more accurate on this measurement task.

## Reproduction

Run from the repository root with the five unpacked data directories. The isolated check uses only the length predictions. The integrated comparison includes all previous warnings and separately measures the effect of the missing-part alarm.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_span_control
python -m normal_parts.site_span_isolated "$BAGS"
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --span
```

## Length checks alone

These rows use the same predicted locations and third-peak rule on all 341 bag photos. They deliberately omit compact inventory and grid predictions. Many annotations cover other types of problems or the entire enclosure. Each pair shows seeds 42 and 7.

| Method | Logical Dice (%) | Mean logical Dice per photo (%) | Complete logical misses of 137 | Healthy alarms of 122 |
|---|---:|---:|---:|---:|
| Joint assignment | 3.36 / 3.47 | 30.40 / 31.13 | 56 / 55 | 9 / 10 |
| Regression | 2.96 / 3.09 | 28.07 / 28.62 | 62 / 61 | 13 / 9 |
| Nearest typical partner | 3.03 / 3.12 | 28.54 / 28.87 | 63 / 62 | 9 / 9 |

Joint assignment recovered six more logical defects than regression in each run. Part of the difference is that regression abstains if neither length looks familiar. Regression can also amplify measurement error. In archived seed 42 measurements on good bag 020, endpoints 63 and 85 were both within seven bins of their normal values. Using 63 as context predicted 74.9 for the other endpoint, enough to cause an incorrect warning.

## Integrated results

The five-product run reproduced all 312 printed control metric rows from the preceding experiment. Only screw bags qualified for the added checks. Both the isolated and integrated fits produced the same two typical endpoints and predicted partner values in each seed.

| Screw bag method | Logical Dice (%) | Mean logical Dice (%) | Logical misses of 137 | Healthy alarms of 122 | Structural Dice (%) |
|---|---:|---:|---:|---:|---:|
| Compact inventory and previous checks | 66.74 / 68.27 | 26.17 / 26.77 | 86 / 84 | 8 / 10 | 3.68 / 4.40 |
| Add joint assignment | 67.84 / 69.31 | 54.81 / 55.78 | 9 / 7 | 17 / 20 | 4.17 / 4.81 |
| Add regression instead | 67.68 / 69.18 | 52.74 / 53.43 | 16 / 14 | 20 / 19 | 4.16 / 4.81 |
| Assignment plus missing alarm | 77.03 / 77.42 | 60.13 / 60.52 | 8 / 6 | 17 / 20 | 4.17 / 4.19 |
| Regression plus missing alarm | 76.90 / 77.31 | 58.07 / 58.17 | 15 / 13 | 20 / 19 | 4.16 / 4.19 |

| Five-product method | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Logical misses of 561 | Physical misses of 432 | Healthy alarms of 575 |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 59.98 / 60.48 | 33.30 / 31.40 | 57.35 / 57.43 | 248 / 245 | 290 / 290 | 24 / 24 |
| Assignment | 60.37 / 60.87 | 33.23 / 31.25 | 57.69 / 57.77 | 171 / 168 | 285 / 286 | 33 / 34 |
| Regression | 60.31 / 60.82 | 33.21 / 31.26 | 57.64 / 57.72 | 178 / 175 | 285 / 286 | 36 / 33 |
| Assignment plus missing alarm | 63.78 / 63.96 | 33.23 / 29.84 | 60.81 / 60.27 | 170 / 167 | 285 / 285 | 33 / 34 |
| Regression plus missing alarm | 63.73 / 63.91 | 33.21 / 29.85 | 60.76 / 60.23 | 177 / 174 | 285 / 285 | 36 / 33 |

Joint assignment is the stronger logical comparison. Most recovered photos came from local length checks. The broad missing alarm recovered just one additional logical photo per seed, yet increased pooled logical Dice by over three points across products. Its effect on large masks needs scrutiny. In seed 7 it reduced structural Dice despite one fewer physical miss.

This development experiment retains manually chosen scale and agreement rules and assumes two recurring lengths. It has more healthy alarms than its predecessor, and the [earlier mobile route](SITE_ROUTE.md) remains stronger on pooled bag logical Dice. The longer-term challenge is learning when a detected endpoint is trustworthy. A useful next test would compare independent estimates of the same endpoint before accepting a large warning.
