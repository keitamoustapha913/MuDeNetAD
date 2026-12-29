# Finding a smooth object when one edge is fragmented

The [missing attachment check](SITE_FREE_ENDS.md) left two narrow foreign objects undetected. In photo 081 one side was visible as a long edge, but the opposite side was split into two shorter detections. In 062 the detector found part of a larger smooth object and missed much of its surface.

## Learning from normal motion

We applied the same geometry check to all five collections. It looks for two recurring lengths at varying orientations. Only screw bags qualified. Their estimated lengths were 115 and 171 pixels. We used the bounding box of reliable endpoints from every third healthy training photo as the search region. This reduced the influence of long reflections at the outer edges of the packaging. Using the full mobile enclosure in an early experiment flagged a healthy bag in the second run.

We reused the [strip classifier](SITE_STRIP.md), fitting it separately at both seeds. It compares normal parallel edges with artificial bright objects blended into healthy photographs. The training sample contained 233 normal edge pairs and 253 or 260 synthetic pairs. We used 107 healthy validation pairs before length filtering.

For a fragmented edge, we require individual overlaps above 2.5 estimated radii. We group centerlines whose endpoint coordinates differ by less than one pixel in total Euclidean distance and whose widths agree within 25% of the candidate width. We sum the supported lengths up to the length of the common edge. This approximation can count overlapping segments twice. We resample brightness and texture along the whole span. Keeping the texture of a single fragment caused a false alarm on a healthy bag in a preliminary check.

Candidates need support longer than half the shorter recurring length. We calibrate the score against the original and joined healthy candidates. Replacing an existing prediction also requires a score above the lower quartile of the synthetic examples. We compare the central highlight with the existing brightness-based extension to the sides and ends.

## Results

Pairs show seeds 42 and 7. Mean structural Dice gives equal weight to all 82 damaged bags.

| Method | Pooled structural Dice (%) | Mean structural Dice (%) | Complete misses |
|---|---:|---:|---:|
| Incoming | 76.916 / 75.311 | 66.719 / 66.407 | 8 / 8 |
| Separate edge pairs with extension | 78.411 / 76.906 | 68.006 / 67.723 | 7 / 7 |
| Joined pairs, central highlight only | 76.808 / 75.269 | 67.988 / 67.705 | 6 / 6 |
| Joined pairs with extension | **78.774 / 77.279** | **69.042 / 68.760** | **6 / 6** |

Both runs recovered 1,887 of 2,151 annotated pixels on 064 and 1,107 of 1,161 on 081. On 062 the central highlight covered only 1,288 of 5,876 pixels. Extension raised that to 5,461. No other predictions changed. The improvement from joining fragments alone depends on 081.

## Verification and limits

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_route "${roots[@]}" --smooth-insert
python -m unittest discover -s tests -p test_site_smooth_insert.py
```

We reused the incoming records, reloaded training images from all five products, fitted the new stage and checked all four alternatives against class, reference area and overlap bounds for 1,568 photographs per seed. A separate replay using cached edge measurements and separately fitted classifiers reproduced the final counts for all 341 bags in both runs. The other four products retained their original counts.

We inspected benchmark errors during development. The geometry trigger, synthetic shapes, length and matching rules, and boundary extension are engineered. This experiment does not establish generalization to an unseen collection. The full pipeline was not retrained from scratch.
