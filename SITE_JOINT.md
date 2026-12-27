# Learning the extent and number of solid parts

After [checking support relationships](SITE_SOCKET.md), three of the four largest connector errors in each run involved extra objects. On photo 049 the first run found 7,487 of 7,795 marked pixels but predicted 16,476. Photo 023 had no prediction for 8,628 marked pixels. The wire relationship alone did not reveal the unusual height of one colored region.

## Discovering the expected shapes

Run the existing paired support discovery on normal training photos. Only splicing connectors qualified. Use the same bright bodies and colored regions as the previous check. Require two of each on at least 90% of the training photos. Learn the median horizontal position of each body in the oriented image and its maximum deviation. Require the two ranges to be disjoint.

Cluster colored heights on normal photos. Each cluster supplies a normal interval and a median physical height. Both fits found the same intervals at 640 pixels along the long edge.

| Colored height in pixels | Median body height |
|---|---:|
| 59–62 | 78.18 |
| 90–93 | 108 |
| 151–155 | 169 |

Require exactly one body in each learned range. Propose a single extra body outside both ranges. If only two bodies appear but just one colored region is present, propose the body farther from that color. With two colored regions, use the nearest physical height to select a cluster. Propose a body if its colored height exceeds the upper limit by more than the interval width. Photo 023 had a colored height of 72 pixels against a normal range of 59–62. Disable the check if any good validation photo produces a candidate. All 60 passed.

## Learning the outline

For each qualifying training photo, sample 256 pixels inside the central 65% of the estimated rectangles and 256 outside rectangles expanded to 140%. Train a small network to separate these examples using brightness, color spread and neighborhood statistics at three scales. These automatically generated labels are approximate. The network receives no defect masks.

Keep the connected region overlapping the candidate rectangle most after thresholding at 0.25 and closing small holes. Expand the outline by five pixels to include transparent edges. A smaller extra object may look unlike any normal body. Use the measured rectangle for it only when the prior prediction is empty or more than twice the rectangle area.

## Connector results

Pairs give seeds 42 and 7. The rectangle control uses the same inventory and height checks.

| Outline | Pooled structural Dice (%) | Mean per damaged photo (%) |
|---|---:|---:|
| Previous | 77.95 / 76.82 | 49.25 / 48.93 |
| Measured rectangle | 82.34 / 81.58 | 51.33 / 51.09 |
| Neural foreground | 79.32 / 78.96 | 50.80 / 50.65 |
| Neural foreground expanded by 3 pixels | 81.93 / 81.11 | 51.39 / 51.12 |
| Neural foreground expanded by 5 pixels | 82.72 / 81.61 | 51.51 / 51.16 |
| Neural foreground expanded by 7 pixels | 82.18 / 80.81 | 51.27 / 50.85 |
| Learned width at neural centroid | 82.48 / 81.32 | 51.49 / 51.14 |

Most of the gain comes from the inventory and height checks. The expanded neural mask added only 0.37 / 0.03 percentage points over the rectangle. On photo 023 the two predictions recovered 8,387 / 8,430 true pixels. On photo 052 narrowing the warning dropped true coverage from 1,402 to 1,231 while reducing predicted area from 9,659 / 10,974 to 2,300.

Each run changed 16 damaged photos. Complete physical misses fell from 20 to 19 and from 18 to 17 of 85. Logical predictions and false alarms stayed unchanged. Across all five products the experimental detector reached 79.44 / 79.28% structural Dice and approximately 87.00% combined Dice. It still passes 11 of 15 pooled targets. The branch assumes two separated bodies, and the checks and expansion radius were informed by benchmark errors. Blind evaluation remains necessary.

## Verification

Run the first command with all five dataset directories in the Bash array roots. The second command replays saved scores. Fresh fits through the live inspector matched all 624 decisions and changed pixel counts. Prior stages were represented by masks with the saved areas.

```bash
python -m normal_parts.site_joint_check "${roots[@]}"
python -m normal_parts.site_joint_results
python -m unittest tests.test_site_joint
```
