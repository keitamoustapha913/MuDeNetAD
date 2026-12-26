# Can learned material appearance separate an extra part from its neighbors?

The [regional detector](PATCH_MASS.md) found 1,562 of 4,985 marked pixels on damaged bag 068 at both starts. We trained a small network to separate the interiors of projected parts from the surrounding material using local brightness and contrast at three scales. We sampled equal numbers from the two groups, leaving out uncertain boundaries. The training targets came from normal inventory estimates.

We removed projected parts at inference and summed positive scores within connected regions. We tested two exclusion widths and three gap-closing widths. Each combination had to exceed its own maximum score on good validation photos. The replay checked all 341 previous predictions per fit against the attachment cache and refitted patch network.

| Exclusion width 9, closing width 15 | Structural Dice at 42 | Structural Dice at 7 |
|---|---:|---:|
| Previous | 77.95% | 80.53% |
| Only on empty predictions | 77.95% | 80.53% |
| Expand any overlapping prediction | 75.42% | 75.04% |
| Require half of the previous area in common | 75.42% | 76.47% |
| Replace any qualifying prediction | 68.49% | 70.14% |

The proposed regions on 068 covered 2,652 and 2,693 correct pixels but scored below the normal limits. Removing the extra margin increased the first proposal from 4,546 pixels to 11,393 without adding any correct pixels. The signal can spread across adjacent healthy material. No tested expansion improved both runs. We excluded this check.

Run `python -m normal_parts.substance_check SEED ROOT ANCHOR_CACHE OUTPUT` for seeds 42 and 7, grouping the compressed JSON records by seed in `normal_parts_substance.json.xz`. Use `python -m normal_parts.substance_results` and `python -m unittest tests.test_substance`.
