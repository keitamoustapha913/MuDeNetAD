# Reconstructing torn enclosure edges

The [strip checkpoint](SITE_STRIP.md) missed two shallow cuts in both runs and one clipped corner in the first. Estimating the boundary from nearby visible material can follow a long cut inward. A convex hull can also skip a missing corner completely.

## Predict the intact boundary

The existing exterior network estimates which pixels look like background. From each side of the fitted rectangle, measure how far the background extends inward. Resample each depth profile at 256 points and scale depths by the learned component radius.

Use every fourth healthy training photo. Add synthetic cuts of random location, depth, width and curvature. Leave some examples unchanged. A one-dimensional convolutional network learns two tasks together. It predicts which locations were altered and reconstructs the original profile. It sees neither product names nor real defect masks.

The alarm score sums predicted cut probabilities weighted by excess depth. Restore the original side length when comparing scores. Without this correction a fold on healthy bag 074 triggered a second-run alarm. The cutoff is the largest of the side's healthy training maximum, the 95th percentile of training maxima across sides and the maximum validation score.

Fill the space between the reconstructed edge and the observed edge. Keep the largest connected region. An existing warning can be replaced only if at least a quarter of its pixels fall in that region. A weaker overlap rule erased much of the inventory warning on logical photo 074. The rectangle assumption, synthetic shapes, score and replacement rules are engineered. Benchmark failures guided these choices.

## Screw-bag replay

Pairs give seeds 42 and 7. Pooled Dice includes healthy alarms.

| Stage | Structural Dice (%) | Mean per damaged photo (%) | Complete misses of 82 |
|---|---:|---:|---:|
| Previous | 63.15 / 62.63 | 49.20 / 51.97 | 20 / 17 |
| Union with earlier warning | 66.57 / 65.16 | 52.76 / 54.76 | 17 / 15 |
| Replace overlapping warning | 66.81 / 65.39 | 53.02 / 55.06 | 17 / 15 |

Both runs recovered photos 012 and 015. On 015 the detector identified 1,955 and 1,929 of 2,482 annotated pixels. On corner 007 overlap rose from 0 to 2,936 pixels and from 1,719 to 2,903 pixels. The replacement sometimes discarded correct pixels. On 004 the first run lost 28 true positives while removing 273 false positives.

Logical and healthy predictions were unchanged. Combined Dice reached 93.52% and 93.48%. With earlier counts for the other four products the five-product replay reached 80.77% and 80.25% structural Dice, with 104 and 105 complete misses in 432 damaged photos. Both runs still passed 12 of 15 product targets.

A repeat fit rebuilt the edge profiles from the same exterior networks, generated the synthetic cuts again and rescanned all 341 bags per seed. Both mask variants matched the replay pixel for pixel in all 1,364 comparisons. Earlier predictions were cached. A complete fresh run and a blind test remain necessary.

## Reproduction

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --indent
python -m unittest tests.test_site_indent tests.test_site_exterior
```
