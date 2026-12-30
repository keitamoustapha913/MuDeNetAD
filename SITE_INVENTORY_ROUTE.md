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

## Verification and outline comparison

A fresh run from all five image directories reproduced all four policy rows above at both seeds. The next experiment asks how much of a regional warning to keep. Add `--outlines` to the command above. The inventory path keeps its original mask for all columns. The remaining collections use the prediction error of the regional network on a 32 by 32 grid.

The [outline classifier](normal_parts/site_inventory_outlines.py) uses edits of 48 healthy photos. Each photo receives a color or texture change, a shifted patch and a patch from another photo. A separate predictor trained on earlier photos produces the errors for this exercise. Region discovery uses the full healthy training collection. A convolutional network learns which cells were edited from the six absolute prediction errors and their magnitude. The deployed regional predictor still uses all healthy training photos.

The following replay used saved in-memory features and refitted the synthetic models. The first nine policies matched the prototype pixel counts on every photograph in both runs. Cutoffs are fractions of the strongest evidence inside the original warning after resizing. The two synthetic thresholds maximize mean or pooled Dice over the artificial examples on the original grid. The fixed thresholds were explored retrospectively. No new warnings can start here.

| Policy in output order | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|
| Unchanged | 61.338 / 61.420 | 26.441 / 28.597 | 57.401 / 57.237 |
| Error at 15% | 62.772 / 62.895 | 27.282 / 30.168 | 59.283 / 59.280 |
| Error at synthetic mean optimum | 59.518 / 58.635 | 30.994 / 30.571 | 56.864 / 55.809 |
| Error at synthetic pooled optimum | 58.095 / 56.244 | 17.630 / 18.065 | 54.385 / 52.711 |
| Edit probability at 15% | 61.403 / 61.751 | 26.240 / 28.272 | 57.659 / 57.652 |
| Edit probability at 30% | 61.615 / 61.030 | 27.804 / 26.664 | 58.428 / 57.242 |
| Edit probability at 50% | 60.552 / 59.417 | 25.926 / 25.919 | 57.461 / 56.137 |
| Error at 15% or probability at 50% | 62.856 / 62.763 | 27.154 / 29.282 | 59.345 / 58.968 |
| Error times (1 + probability) at 10% | 62.805 / 63.038 | 27.244 / 29.975 | 59.292 / 59.349 |
| Error or probability at 15% | 61.897 / 61.987 | 25.981 / 28.415 | 58.005 / 57.826 |

The weighted outline increased mean combined Dice from 25.524 / 24.825% to 26.700 / 25.974%. It kept all 342 / 331 logical hits but lost the only overlap on damaged pushpin photo 004 in both runs. The last policy retained every hit at some cost to pooled structural Dice. All policies kept the same 55 / 49 healthy alarms. The simpler error threshold performed similarly to weighting. The cutoff also differs, so these results do not isolate a benefit from the classifier.

For breakfast box logical defects at seed 42, the 15% error rule removed 1,106,968 excess pixels but also removed 182,512 correct pixels. For connectors the bigger obstacle was missing warnings entirely. At seed 42 all 78 missed logical photos had empty predictions, accounting for 1,438,952 missed pixels. Improving region compatibility checks is a higher priority than further outline tuning there.

A subsequent full `--outlines` run from the image directories reproduced all ten rows at both seeds.

## Checking the gap between discovered regions

Use `--gap` instead of `--outlines` to compare six policies. When the weighted prediction is empty, the [gap check](normal_parts/site_gap_mass.py) looks for two nonoverlapping regions along their largest separation. Only bottles and connectors had this layout among the regional collections. A [neural foreground model](SITE_BORDER_LINK.md) learns to distinguish colors sampled across healthy photos from colors at their borders. We sum its response across each column of the gap after orienting the pair horizontally. The median across columns estimates how much material is present. We compare all columns against the half with least variation in healthy training images, retaining ties.

Values outside the range seen in healthy training and validation photos trigger a warning. Surplus material highlights observed foreground. For missing material we compare highlighting the whole gap, highlighting its typical foreground from healthy training photos, and excluding still-visible material from that typical foreground. Pair selection and thresholds remain engineered. No product names or supplied coordinates enter the check.

| Policy | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Logical hits | Healthy alarms |
|---|---:|---:|---:|---:|---:|
| Weighted baseline | 62.805 / 63.038 | 27.244 / 29.975 | 59.292 / 59.349 | 342 / 331 | 55 / 49 |
| All columns, whole gap | 62.765 / 62.943 | 26.432 / 28.992 | 59.054 / 59.070 | 358 / 348 | 56 / 50 |
| All columns, typical area | 63.327 / 63.604 | 27.088 / 29.772 | 59.709 / 59.804 | 358 / 348 | 56 / 50 |
| Stable columns, whole gap | 62.675 / 62.797 | 26.506 / 29.080 | 58.980 / 58.954 | 359 / 350 | 55 / 49 |
| Stable columns, typical area | 63.307 / 63.617 | 27.125 / 29.816 | 59.693 / 59.819 | 358 / 349 | 55 / 49 |
| Stable columns, missing area only | 63.338 / 63.642 | 27.170 / 29.871 | 59.733 / 59.853 | 358 / 349 | 55 / 49 |

We replayed the five collections using cached grids, layouts and baseline counts. Refitting the foreground networks reproduced every fallback pixel count for both seeds. The final row gained 16 / 18 logical and three structural overlaps per run, all on connectors. One new logical warning in each run missed the defect entirely. Mean logical Dice increased from 38.182 / 37.209% to 39.973 / 39.236%. Structural Dice declined because the added outlines covered too much healthy material. These results remain retrospective and below the research targets.

The [local reference experiment](SITE_LOCAL_REFERENCE.md) tests when a similar healthy patch should narrow these warnings.
