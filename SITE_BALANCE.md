# Can the network learn that a normal mixture stays balanced?

The [regional membership check](SITE_DENSITY.md) detects shortages when patches stop looking like their usual region. A full region can still contain the wrong assortment. For example, a tray of three oranges can occupy the same space as two oranges and a nectarine. The model sees only normal photographs, with no supplied counts, fruit identities or compartment coordinates.

## A training signal from mixing normal photos

For each region shared by the two patch-location networks, split its grid cells approximately in half along twelve directions. A small network transforms each patch's color and texture into eight numbers. Average each number over the region. We want a number whose average varies little across normal photos, but changes when we combine one half from one photo with the complementary half from another. A constant number would fail the second condition.

Training uses 24 photos and up to 192 shared grid positions per batch. For each of the eight outputs, divide the variance of intact averages by the mean variance of mixed averages, adding 0.0001 to each variance. Minimize the mean of the eight ratios. The network receives no absolute position as an input. Spatial positions are used to form the training pairs.

## Checking the learned relationship

On normal validation photos we estimate how much the two halves would vary if independent by adding their variances, then averaging across cuts. We divide this by the observed variance of the intact average, again with 0.0001 smoothing. A ratio above one means the two sides tend to compensate each other. We compare this with the same calculation on standardized patch measurements without the network. The ratio measures a statistical relationship. It cannot establish that the network counted individual objects.

## When to apply the warning

The fruit region had validation ratios of 2.77 and 2.75 for the two starts, compared with 1.62 for raw measurements. For the selected output at each start, take the absolute deviation from the validation median divided by the largest such validation deviation. Both starts must exceed 1.5 in the same region and both validation ratios must reach two. The winning region maximizes the smaller of the two deviations. Each start may select a different learned feature.

Applying this rule everywhere reduced five-product pooled logical Dice to 68.92% / 68.79%. Even a slight movement of a boundary can create opposing changes in two halves. We added two checks on validation photos. Relative to the average spatial variance within photos, the independent variance estimate must reach 2% and the mean variance over photos at each location must reach 50%. We also retain an earlier prediction if its area exceeds 120% of the proposed region. This preserves existing multi-region warnings when the balance model highlights just one part.

These checks alone still reduced logical Dice to 78.92% / 78.83%. As in the preceding experiment we preserve earlier predictions for collections with multiple normal color groups. The final rule changes only breakfast boxes. This is a manually selected restriction on a learned grouping. We compared thresholds after inspecting errors, so this is a retrospective experiment. A further control using the same restrictions with raw measurements changed no predictions.

## Results

Pairs show earlier detector starts 42 and 7. Both use the same two balance networks and their common decisions. The network supplies one region outline, expanded by one grid cell. This is imprecise for small defects.

| Breakfast box measure | Previous | With balance check |
|---|---:|---:|
| Logical Dice (%) | 74.52 / 73.97 | 78.49 / 77.95 |
| Mean logical Dice per photo (%) | 65.69 / 65.18 | 69.95 / 69.39 |
| Completely missed logical photos | 11 / 11 | 8 / 8 |
| Structural Dice (%) | 67.23 / 66.40 | 65.37 / 64.59 |
| Completely missed structural photos | 67 / 64 | 66 / 63 |
| Combined Dice (%) | 73.80 / 73.13 | 76.36 / 75.69 |

Only filling blank masks reached 76.41% / 75.88% logical Dice on boxes. Allowing replacement helped when an earlier outline covered only part of the wrong mixture. On logical example 052, coverage rose from 45,283 to 83,782 of 85,304 marked pixels in the first run. On structural example 014 the 88,692-pixel region covered all 4,178 marked pixels but included 84,514 extra pixels. This illustrates why fewer complete misses can coincide with lower pooled structural Dice.

Across all five collections pooled logical Dice rose from 79.53% / 79.37% to 80.37% / 80.19%, combined Dice from 77.24% / 77.28% to 77.86% / 77.90%, and structural Dice fell from 55.69% / 57.13% to 54.84% / 56.26%. Logical misses fell to 46 / 43. Good-photo alarms remained at 21 / 23. Both bottles and boxes remain below 80% logical Dice individually. The stronger standalone detector is unchanged.

## Reproduction

Run `python -m normal_parts.site_balance_check` with the five collection directories. Run `python -m normal_parts.site_balance_results` to replay the saved counts. The rows marked `single` with both starts use the final comparison. Use `normal_parts.site_balance.single_group_inspect` for live inference.

A fresh live refit with empty prior masks reproduced all 275 box decisions and all 18 proposal overlap and area counts. This check covers the balance stage separately. The replay uses the actual earlier areas for the replacement safeguard.
