# What remains between the supports?

After [checking repeated components](SITE_LINK_CELLS.md), the detector still missed loose objects against patterned backgrounds. The network that recognized unfamiliar links already distinguished smooth material from the background. We tested whether it could find unexpected material elsewhere in the gap.

We first remove all visible color fragments from the texture prediction. Removing only continuous links left large false warnings along interrupted wires. The remaining texture must cover more than 1.5 times the largest connected area observed on healthy validation images. In a separate check, a colored object detached from both ends must cover more than the square of the learned link width. We combine both masks only when the incoming prediction is empty.

## Paired evaluations

| Seed | Method | Structural Dice | Mean per damaged photo | No overlap |
|---|---|---:|---:|---:|
| 42 | Incoming | 82.835% | 39.322% | 43/85 |
| 42 | Detached color only | 83.404% | 41.784% | 40/85 |
| 42 | Residual texture only | 83.911% | 44.326% | 34/85 |
| 42 | Both | 84.468% | 46.788% | 31/85 |
| 7 | Incoming | 82.077% | 38.576% | 44/85 |
| 7 | Detached color only | 82.640% | 41.012% | 41/85 |
| 7 | Residual texture only | 83.166% | 43.437% | 36/85 |
| 7 | Both | 83.716% | 45.874% | 33/85 |

At the unscaled validation maximum the texture check flagged a healthy photo at seed 7. The 1.5 multiplier removed that alarm and lost one damaged case at that seed. We selected it after reviewing test results, so the benchmark remains retrospective.

A fresh end-to-end evaluation reproduced both combined-method rows. Across 312 connector photos, combined Dice reached 93.550% and 93.487%. Logical Dice stayed at 94.022% and 93.994%. Neither final run flagged a healthy photo. Some recovered cases have little overlap. For example, on photo 038 just 48 of the 286 predicted pixels were correct at both seeds. Pooled structural Dice remains below 85%.

Append `--span-residual` to the [cell evaluation command](SITE_LINK_CELLS.md#reproduction). This also enables the original link texture model. Run `python -m unittest tests.test_site_span_residual tests.test_site_span_texture tests.test_site_link_cells` for focused checks.
