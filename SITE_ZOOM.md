# Learning how large a repeated part looks

If the camera moves closer, a pin occupies more pixels. Looking for the old size can put its estimated center in the wrong place. The [count check](SITE_RECOUNT.md) learned to tolerate occasional weak detections, but still received a radius chosen by a ratio of two percentiles.

## Choosing a size from healthy images

We scan every sixth healthy training photo for peaks at twelve radii. Alternating samples supply separate sets for fitting and checking a proposal. At each radius, sorting peaks from strongest to weakest gives 19 candidate boundaries from two through twenty parts.

One network per collection learns to compare neighboring ranks across all radii. A practice example uses the strengths of two neighbors on 16 sampled views. We make a separated example by sorting the combined strengths into two halves and increasing the upper half by one standard deviation of the original values. Without this extra margin, some background patterns scored like groups of components. The original pairs provide noisy negative examples because a genuine boundary may already separate them.

Each candidate must have a positive neural score on both sets. We take the lower score, convert it to a probability and add half the probability at each adjacent radius for the same count. Neighbors cannot turn a rejected candidate into an accepted one. At a large radius, suppressing the region around each detected peak can exhaust the image. We exclude radii where either set lacks a complete list of 21 peaks in at least half the photos.

The [position comparison](SITE_SPACING.md) checks whether the centers recur in fixed places. When they do, we search the integer radii between the adjacent coarse choices. At each radius we estimate site coordinates on one set and match detections from the other set one to one. The lowest mean position error wins. Free-moving parts skip this step. The full training and validation count checks still have to accept a repeated population. For rejected proposals the old ratio remains available as diagnostic metadata only.

The scan, radius grid, simulated margin, neighboring weights and position matching are engineered. Both networks learn from healthy images. No product names or annotated defects enter this decision.

## What we measured

The original working size has a long edge of 640 pixels. We resized healthy photos by 0.8 and 1.25, then added 0.9 and 1.1. The 0.9 tray result motivated the integer search, so the four sizes are development checks. Their results do not establish blind generalization.

For each size, we fit the scale search on resized training examples. We then find centers on resized validation images, undo the resize and match to the original detector's centers on the same photographs. The measurements below are mean shifts in original pixels. They measure consistency with the original detections. No annotated center locations were supplied.

| Product | Resize | Original ratio | Neural search | With site refinement |
|---|---:|---:|---:|---:|
| Screw bags | 0.80 | 2.576 | 1.679 | 1.679 |
| Screw bags | 0.90 | 1.797 | 2.399 | 2.399 |
| Screw bags | 1.10 | 1.533 | 1.798 | 1.798 |
| Screw bags | 1.25 | 2.024 | 1.399 | 1.399 |
| Pushpins | 0.80 | 3.920 | 3.920 | 3.920 |
| Pushpins | 0.90 | 6.501 | 10.245 | 3.000 |
| Pushpins | 1.10 | 6.120 | 6.120 | 2.233 |
| Pushpins | 1.25 | 2.576 | 2.576 | 2.609 |

There are 240 matched centers per size on 60 bags and 1,035 on 69 trays. Averaged over sizes, bag drift fell from 1.98 to 1.82 pixels. The two intermediate sizes got worse. Tray drift fell from 4.78 to 2.94 pixels. At 0.9 the largest tray shift increased from 91.37 to 191.77 pixels, even though the number of shifts over 30 pixels fell from fourteen to eight. One missed position can force a distant one-to-one assignment.

The neural search proposed a radius of 8 on smaller bags, compared with 5 without neighboring support. On trays the position check adjusted 24 to 27 at 0.9 and 30 to 33 at 1.1. On smaller breakfast boxes the original ratio and the neural search without the complete-ranking check both proposed four centers at radius 38. These corresponded to corners. Rejecting exhausted scans prevented this proposal at all four seeds.

At the original resolution, all five live strategies, population records and center coordinates matched the previous selector. The new coarse choice was stable at all four seeds. For trays the complete selector also retained fifteen fixed sites at all four resized resolutions. Only the coarse choice was repeated across seeds. The final refinement and complete route comparison used seed 42.

## Reproduction

Use the five collection paths in the roots array, with bags and trays at indices two and three.

```bash
python -m normal_parts.site_zoom_check "${roots[@]}"
python -m normal_parts.site_zoom_centers "${roots[2]}" "${roots[3]}"
python -m unittest tests.test_site_zoom tests.test_site_spacing tests.test_site_recount
```

The first command compares the original and live routes at working size. For each resize it prints the original proposal and four sets of coarse proposals at seeds 42, 7, 13 and 31. They omit the training margin, allow incomplete scans, omit neighboring support and use all three, respectively. The second command reports median, mean, 90th percentile and maximum center drift at seed 42, followed by the number of shifts greater than the original search radius. The photo sets are reused across sizes. These comparisons do not remeasure defect localization.
