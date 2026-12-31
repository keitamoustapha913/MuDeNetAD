# How surprising is a pit on this surface?

The [indentation detector](ITEM_INDENT.md) confused natural stem recesses with damage. Three healthy training photos exceeded the validation limit. Dropping the highest validation score would have produced one healthy test alarm. Raising the raw threshold to cover training as well would have lost all three new recoveries.

## Predicting the healthy response

A first attempt classified small patches around the strongest healthy responses against artificial dents. Even after giving extra weight to the top 5% of healthy peaks, this approach suppressed two of the three real recoveries. A healthy recess and a damaged surface can look very similar in isolation.

The [context experiment](normal_parts/indent_context.py) asks how strongly the existing surface detector normally responds on similar material. For each discovered item it measures mean color and color variation in four concentric regions around the strongest response. Two small networks predict that response from the 24 measurements, using healthy training crops only. For positive responses we subtract the average prediction and keep the positive excess. A high score now means the original warning was stronger than expected for its surroundings.

We divide training photographs into five groups by sorted index modulo five. All three crops of each photo stay together. For each group we train the context networks on the other four groups, then score the withheld items. Only the context networks are refitted in these folds. Item discovery and the earlier dent networks used the full training split. The final context models use all training photos.

| Calibration evidence | Maximum excess |
|---|---:|
| Training crops with final context models | 3.491 |
| Healthy validation crops | 3.111 |
| Withheld training photos, five folds | 3.976 |
| Healthy test crops, excluded from calibration | 1.876 |

Five withheld training photos exceeded the first two maxima. We include the highest withheld score when setting the limit. Removing the highest validation score now leaves that limit unchanged. Zero training exceedances are a consequence of calibration. They give no independent evidence of generalization.

## Where the decision remains fragile

| Previously recovered box | Excess | Dice |
|---|---:|---:|
| 054 | 3.991 | 78.20% |
| 060 | 5.629 | 58.78% |
| 071 | 4.490 | 41.08% |

The weakest recovery clears the five-fold limit by about 0.015. Changing only the fold count to three, seven or ten produced maxima of 3.993, 3.8495 and 5.171 respectively. Three folds would lose 054 and ten would lose both 054 and 071. Benchmark feedback informed development, including the choice of features. This remains an experimental alternative.

The [simulation control](normal_parts/indent_context_control.py) places one artificial dent in each of 186 healthy validation crops. The strongest response landed inside the simulated footprint in all 186. The original gate accepted 180 and the context gate accepted 174. The control was evaluated using saved in-memory response fields. The validation images also contributed to calibration.

## Reproduction

Run in the vision environment from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -m normal_parts.indent_context "${roots[@]}" | cmp - normal_parts_indent_context_results.json
python -m normal_parts.indent_context_results "${roots[@]}"
python -m normal_parts.indent_context_control .artifacts/cross/breakfast_box
python -m unittest tests.test_indent_context
```

The replay applies both gates independently to the same archived counts from before the indentation experiment. It compares annotated area, overlap and predicted area per photo. Equal counts alone cannot prove identical mask geometry. Both earlier runs share the new models. Only breakfast boxes qualified.

Direct comparison of the prototype masks in memory showed that the context check suppressed two proposals, 030 and 080. Both already had earlier predictions, which take priority. The four retained proposals matched the original masks pixel for pixel. The new gate removed a completely misplaced proposal on 080, but also discarded 688 correctly identified pixels in the unused proposal on 030.
