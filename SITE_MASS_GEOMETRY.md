# Discovering repeated positions from changing material

The [visible inventory experiment](SITE_VISIBLE_INVENTORY.md) still used votes from circular edges to find recurring locations. We asked whether the learning objective for contents could also discover where the sites are. No circular edge votes, supplied number of sites, product identifier or earlier center predictions enter this path.

## From a whole photograph to individual sites

1. Fit the [stable mass network](SITE_STABLE_MASS.md) to the entire photograph as a single region. The network rewards colors with a consistent combined response across healthy images and little response in the median image. We sample every second pixel along each axis.
2. Average the learned response at each position. Apply Otsu's threshold and use the centroids of connected regions at least half the area of the largest. Fewer than two regions gives no repeated layout.
3. Treat each proposed center as an adjustable parameter. A pixel can initially contribute to several nearby centers, with probabilities determined by squared distance. Over 250 Adam updates we sharpen the assignment. We minimize variation in the amount across all sites and photos, with a small penalty for moving far from the original proposals.
4. The boundary version also rewards uncertain assignments at high-contrast locations in the median healthy photograph. Adjacent sites compete for those pixels. Maximizing contrast where they compete pulls their shared boundary toward visible separators. Neither a row count nor an orientation is specified.
5. Freeze the positions and refit the material network within their nearest-site regions. For the full route require zero occupancy alarms on healthy validation images. Also require the learned borders to coincide with stronger validation contrast than at least 99% of their cyclic translations. We compute this rank by cross-correlation with the median validation image's local contrast. This is a selection heuristic. Translations are correlated and the rank is not a statistical significance test.
6. When the occupancy check finds no quantity violation, use the existing [learned detail and visibility checks](SITE_VISIBLE_INVENTORY.md). The full route is available through `VisibleInventory.learn_from_mass(train, validation, seed)`. A result of `None` means the collection did not qualify.

## Why adjust the centers?

A typical pin position can be off-center within its compartment. Dividing the image by those initial positions can split a single intact part across two neighboring areas. A comparison on healthy validation images found 12 / 13 warnings in 69 trays before adjustment and zero after it. The aligned boundaries ranked above 99.99% of their translations in both runs.

The following rows isolate the quantity check on pushpins. Pairs give seeds 42 / 7. A hit means some overlap on a logical defect. Mean Dice gives every logical photograph equal weight. Pooled Dice includes healthy false positives. Structural alarms count nonempty masks, regardless of correctness.

| Positions | Healthy alarms / 138 | Structural alarms / 81 | Logical hits / 91 | Mean logical Dice | Pooled logical Dice |
|---|---:|---:|---:|---:|---:|
| Initial centroids | 55 / 55 | 53 / 51 | 78 / 78 | 56.95 / 57.02% | 66.08 / 66.06% |
| Balance material | 0 / 0 | 13 / 12 | 78 / 78 | 70.61 / 71.65% | 86.09 / 86.86% |
| Also align boundaries | 0 / 0 | 14 / 13 | 78 / 78 | 73.62 / 74.33% | 91.10 / 91.33% |

All three methods found the same number of logical defects. The gains came from fewer healthy alarms and better outlines. The other 13 logical defects require evidence beyond quantity.

## Reproduction

```bash
python -m normal_parts.site_mass_geometry_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS"
python -m normal_parts.site_mass_geometry_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --complete
python -m normal_parts.site_mass_geometry_check "$PINS" --complete --rotate
python -m normal_parts.site_mass_geometry_probe
python -m unittest tests.test_site_mass_geometry tests.test_site_visible_inventory tests.test_site_persistent_detail tests.test_site_stable_mass tests.test_site_center_field tests.test_site_correspond tests.test_site_correspond_flags
```

The first command reports diagnostics even for rejected proposals. The second applies the validation checks before scoring. The rotation test repeats training with all images rotated counterclockwise by 90 degrees. The experiment is retrospective. The connected-region rule, color representation, loss weights, neighborhood sizes and validation criteria are engineered. This work does not change the five-product benchmark detector.

## Selection and full scoring

Only pushpins passed the complete selection rule at both seeds. Breakfast boxes and screw bags did not produce two comparable regions. Bottles proposed two regions at seed 42, then failed validation. At seed 7 they produced no repeated layout. Connectors produced two regions with stable amounts, yet their boundaries ranked above only 30.53 / 15.97% of shifts. The quantity check alone overlapped zero connector logical defects. A consistent amount is insufficient evidence of compatible connections.

| Full tray inspection | Positions | Healthy alarms | Structural alarms | Logical hits | Mean logical Dice | Pooled logical Dice |
|---|---:|---:|---:|---:|---:|---:|
| Previous gradient search | 15 / 15 | 0 / 0 | 14 / 15 | 91 / 91 | 85.60 / 86.37% | 91.81 / 92.01% |
| Learned material and borders | 15 / 15 | 0 / 0 | 14 / 14 | 91 / 91 | 85.48 / 86.29% | 91.40 / 91.63% |
| Relearn after a quarter turn | 15 / 15 | 0 / 0 | 14 / 14 | 91 / 91 | 85.86 / 86.66% | 91.84 / 92.02% |

The learned route removes the circular shape assumption at a small cost to overlap on the original trays. The rotation test uses the same photographs for retraining and does not test transfer to a new product.

## Generated layouts reveal a location error

The probe puts one movable rectangle in each compartment. It generates 120 healthy training images, 30 validation images and 60 further healthy images per layout. In each of 60 paired tests it removes one rectangle and marks that entire compartment as the target. Missing positions cycle through every site. This measures the geometry and quantity checks alone.

Each run discovered the correct count, raised no healthy alarms and overlapped all 60 missing sites. Mean Dice exposed a problem. The original optimizer reached 37.94 / 38.02% on two by three, 93.86 / 93.88% on three by four and 44.92 / 44.92% on two by five. On the two-row layouts, centers moved beyond the image even as the shared boundary stayed in the correct place. The outline uses center positions as well as boundaries, so much of each predicted region was clipped away.

## Correcting off-image centers

Moving two centers equally far away from their shared boundary can leave the partition unchanged. Constraining the centers closer to their starting points helped the two-row examples but lowered pooled quantity Dice on the original trays. Instead, when any fitted center falls outside the photograph we compute the centroid of every visible nearest-site region. This gives each site a physical location within the image. We revert to the starting proposals if any region is empty. In-frame fits pass through unchanged.

| Generated layout | Before, mean Dice | After, mean Dice |
|---|---:|---:|
| Two by three | 37.94 / 38.02% | 99.44 / 99.21% |
| Three by four | 93.86 / 93.88% | 93.86 / 93.88% |
| Two by five | 44.92 / 44.92% | 99.12 / 99.13% |

The correction maintained all 60 hits and zero healthy alarms per layout and seed. We recomputed the boundary-aware fits on all original collections with proposals and verified that every set of centers remained unchanged. This check targets a specific ambiguity on generated layouts. It does not establish accuracy on unseen industrial products.
