# Learning to recognize surface reflections

The [surface check](SITE_SHINE.md) compared a pixel with four hand-selected pairs of neighbors. Its average over a wide window suppresses isolated bright spots, including some genuine short reflections. We tested whether a convolutional network could learn a warning directly from healthy image patches and synthetic highlights. The two methods share the learned search region and the downstream outline procedure.

## Training and calibration

The learned region supplies grayscale patches of 25 by 25 pixels at eight-pixel intervals. Centers must be more than 16 pixels inside the visible surface. We subtract a local nine-pixel mean to reduce sensitivity to uneven lighting. The two training runs supplied 46,269 and 46,309 patches.

Each training step pairs 32 healthy patches with copies containing curved bright bands of varying width, length, direction, position and strength. A three-layer convolutional classifier learns to distinguish the copies over 600 steps. No annotated defects enter training. The simulation assumes that bright bands are important, and the window, spacing and pooling remain hand-selected.

One strong response produced false alarms on healthy boxes 029 and 088 at seed 42 and 088 at seed 7. We compared averaging the highest one, two, three, four, six and nine scores. Three was the smallest tested count that removed those alarms in both runs. The patches may overlap. The strongest patch supplies the location. The highest three-patch average across healthy training and validation images sets the limit, 7.1605 and 11.5816. This pooling decision used benchmark feedback.

## Checks on real photos

We refitted the surface stage for each seed and inspected every empty prediction from the [preceding neighborhood stage](site_inventory_zone_counts.csv). All 550 rows of predicted area, annotated area and intersection matched the [direct comparison](site_shine_counts.csv). Both methods recovered structural photos 006, 015, 019 and 022, with no additional healthy alarms. This comparison checks areas, not exact pixel identity. Earlier nonempty predictions were carried forward.

Two alternate classifier starts, 13 and 31, on the same regions also flagged just those four photos. For a simpler control we averaged the absolute local brightness residual in each patch and pooled the top three using the same healthy calibration. It flagged those four and healthy photo 003 at each seed. Squared residuals avoided that alarm but missed 015.

## Checks with new artificial reflections

We added a tapered curved highlight at a randomly selected visible patch in each of 62 healthy validation photos. A hit requires a warning and a peak within 16 pixels of the chosen center. Every warning in this comparison met that distance criterion. The two draws reuse the same underlying photos. The generator is similar to training and its results do not establish an advantage on real defects.

| Model seed | Edit seed | Direct hits | Learned hits |
|---|---:|---:|---:|
| 42 | 2042 | 8/62 | 42/62 |
| 42 | 3042 | 16/62 | 50/62 |
| 7 | 2007 | 12/62 | 41/62 |
| 7 | 3007 | 10/62 | 40/62 |
| Total | | 46/248 | 173/248 |

This replaces the initial reflection decision. The learned surface discovery, line and color refinement, graph cut and connected area rules remain unchanged. Other product categories retain their earlier results.

## Reproduction

Use `--shine learned` in the [inventory command](SITE_INVENTORY_TOTALS.md#reproduction). Bare `--shine` or `--shine direct` retains the previous method. For the artificial comparison run the following command with the breakfast box directory.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m normal_parts.site_highlight_check breakfast_box
```
