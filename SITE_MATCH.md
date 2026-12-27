# Can the surrounding parts help spot a mismatch?

A label can look ordinary on its own and still be wrong for the liquid. We tested whether a small neural network could learn this distinction by comparing real combinations with patches swapped between good photos. We identified related locations by measuring which parts varied together across training images.

This experiment extends the [shared selector](SITE_ROUTE.md). For bottles, boxes and connectors, an extra alarm can release an existing outline when the selector would otherwise leave the photo blank. The outline stays fixed. Bags and pushpins keep their existing predictions.

## Results across 1,568 photos

Each pair shows seeds 42 and 7. We averaged the eight strongest patch scores and required that average to exceed every good validation photo's average for the product. Dice values pool pixels across all five products.

| Alarm | Logical Dice (%) | Logical misses | Good photos flagged | Structural Dice (%) | Combined Dice (%) |
|---|---:|---:|---:|---:|---:|
| Original selector | 65.95 / 66.11 | 144 / 146 | 16 / 17 | 24.50 / 26.94 | 62.62 / 63.03 |
| Extra local comparison | 65.89 / 66.05 | 138 / 140 | 19 / 20 | 35.61 / 38.19 | 63.24 / 63.67 |
| Extra neural comparison | 65.99 / 66.22 | 133 / 134 | 19 / 20 | 25.37 / 27.81 | 62.71 / 63.17 |

The neural comparison recovered overlap on 11 and 12 logical defects at the cost of three extra false alarms per run. The simpler local comparison helped physical damage more. The small change in logical Dice gives little evidence of better outlines. The main inspector stays unchanged.

Run `python -m normal_parts.site_match_check` with the five dataset directories as arguments to regenerate scores. Run `python -m normal_parts.site_match_results` to replay the comparisons including peak and whole-image averages. The transfer control excludes one product from training the extra classifier only. Its reference photos and the original detector still use that product. Development used benchmark feedback, so this is not a blind test.
