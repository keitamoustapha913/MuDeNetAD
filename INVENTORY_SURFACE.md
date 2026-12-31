# Using learned inventory to interpret a surface mark

Six of the seven completely missed damaged breakfast boxes contained fruit defects. A dark center may be a normal stem on one object and a puncture on another. We tested whether learning identities from repeated healthy groups makes these locations easier to find.

## Learning without object names

The existing repeated-item detector supplies crops. The [clustering step](SITE_ORBIT.md) proposes two visual groups with a recurring inventory of two objects of one type and one of the other. The initial assignments satisfy that inventory on just 260 of 351 training photos.

A small network sees one crop at a time. We warm it up on cluster assignments for 25 steps. Over the next 225 steps it learns to maximize the probability of the recurring count. For three objects and one rare item, any of the three positions could hold that item. We add the probabilities of those possibilities. The implementation uses a recurrence over counts, so it avoids enumerating assignments. At inspection time each crop is classified independently. The inference code never forces the intended quantity.

The control trains on cluster labels for all 250 steps. The wider view summarizes color and texture across the object interior. A second summary uses half that radius. The decision to add the central view followed inspection of three healthy test failures, making the comparison retrospective.

| Training and view | Training count matches /351 | Validation /62 | Healthy test /102 |
|---|---:|---:|---:|
| Cluster labels, both views | 260 / 260 | 55 / 53 | 75 / 75 |
| Inventory likelihood, wide view | 351 / 351 | 62 / 62 | 99 / 99 |
| Inventory likelihood, both views | 351 / 351 | 62 / 62 | 101 / 102 |

Each cell gives seeds 42 and 7 in order. Count consistency is indirect evidence. Two exchanged labels can preserve the total. These measurements do not establish semantic identity accuracy.

## Where is the suspicious patch?

We compare each local color and texture descriptor with a Gaussian estimated on healthy training patches. The pooled control uses all objects. The second model uses only objects assigned the same type. The third score subtracts pooled squared Mahalanobis distance from type-specific distance. A high difference means a patch looks more unusual on this particular object than on the collection as a whole.

The table counts photos where the single highest-scoring point falls inside a reference mask. It includes all 90 damaged boxes, including damage outside the selected region. Both training seeds gave the same counts. The window widths are in descriptor cells. We include the full exploratory sweep because test results informed the comparison.

| Score | 1 | 3 | 5 | 7 | 9 |
|---|---:|---:|---:|---:|---:|
| Pooled | 5 | 5 | 10 | 12 | 14 |
| Type-specific | 6 | 8 | 13 | 16 | 18 |
| Difference | 17 | 23 | 24 | 21 | 17 |

The five-cell difference score put the top point inside four previously missed defects (049, 063, 066 and 069). None exceeded the highest healthy validation score. Only 017, 046 and 048 had both a correct point and an alarm. Two healthy test photos also exceeded the threshold. This experiment improves candidate ranking but provides **no new confirmed recoveries**. The baseline stays unchanged. The next problem is distinguishing low-contrast marks from legitimate high-scoring variation before deciding whether to draw an outline.

## Reproduction

Run `python -B -m inventory_surface_check` with the five collection directories. The [records](inventory_surface_results.txt) use an empty list when no eligible region was discovered. Run `python -B -m inventory_windows BREAKFAST_ROOT` to reproduce the [window comparison](inventory_windows_results.txt). Photo indices refer to sorted structural filenames. The window sweep used the same in-memory crops. All six unsmoothed score records agree with the separate evaluation, including thresholds and photo indices.
