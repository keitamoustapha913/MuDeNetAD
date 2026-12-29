# Following a foreign object's color into shadow

The [previous model](SITE_RAGGED_EDGE.md) marked the bright central part of an unexpected object on screw bag 057. On 059 it marked the head but missed much of the shaft. Less saturated pixels still shared the color of the warning.

## Method

The optional `--color-reach` check considers a single connected warning from the color or unexplained edge detector. Later changes to the warning disqualify it. It must cover at least two thirds of its convex hull. This excludes thin rings where the adjacent metal may belong to a different object.

Subtract average brightness from each smoothed color. Project the result onto the mean color direction of the warning. Estimate the 99th and 99.9th percentiles for that direction from the 60 healthy validation images, sampled every eight pixels. Follow connected pixels above the lower cutoff, closing short gaps. Require at least 10% of the added area beyond the two-pixel smoothing margin to exceed the higher cutoff. Search within twice the learned span scale and reject changes that more than double the area.

The normal color reference and scale come from healthy photos. The source selection, shape checks and thresholds are manually chosen. This is a statistical extension of existing neural warnings. Benchmark errors guided the design.

## Verification

We replayed all 341 photos per seed. OpenCV pixel counts independently reproduced the mask totals, including 1,603 healthy false pixels at seed 42 and zero at seed 7. Other products retain their preceding masks. Fresh end-to-end runs of this checkpoint (13f3cea) completed on all 1,568 photos per seed. They reported 89.551% and 89.417% pooled logical Dice, 86.778% and 86.262% structural Dice, and 89.288% and 89.122% combined Dice. These figures predate the later component surface and connector experiments.

| Measure | Seed 42 | Seed 7 |
|---|---:|---:|
| Incoming structural Dice | 84.471% | 85.017% |
| Allow any compact warning | 84.795% | 85.384% |
| Restrict to unchanged color and edge warnings | 85.073% | 85.520% |
| Mean structural Dice per damaged photo | 76.759% | 76.521% |
| Correct / false pixels added on 057 | 1,141 / 170 | 1,165 / 170 |
| Correct / false pixels added on 059 | 509 / 1 | 243 / 1 |

Only these two photos changed. Unrestricted growth also extended a logical warning and marked extra background in a healthy photo. The selected check preserved all logical and healthy masks and recovered no complete misses.

## Sensitivity

| Change in isolation | Structural Dice, seed 42 / 7 |
|---|---:|
| Lower percentile 98.5 | 84.682 / 85.528% |
| Lower percentile 99.5 | 84.813 / 85.153% |
| Higher percentile 99.85 | 85.073 / 85.520% |
| Higher percentile 99.95 | 84.673 / 85.113% |
| Radius 28 instead of 38 | 85.026 / 85.520% |
| Radius 48 instead of 38 | 85.073 / 85.520% |

We also removed one structural photo at a time from the pooled counts, keeping all healthy alarms. Fourteen of 82 omissions dropped the first run below 85% and two dropped the second below 85%. Removing 061 gave the lowest results at 84.046% and 84.532%. Passing this retrospective benchmark is fragile. It does not establish generalization.

See the [shared command, counts and individual photo means](SITE_INVENTORY_TOTALS.md).
