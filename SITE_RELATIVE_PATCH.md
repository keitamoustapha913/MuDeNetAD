# Does a patch look normal for its distance from a component?

The [previous detector](SITE_CELL_DAMAGE.md) missed 45 of 90 damaged breakfast boxes in both runs. It could also mark an entire compartment for one small defect. On structural photo 017 the first run highlighted 91,072 pixels for a 5,580-pixel defect.

## Learning from healthy objects

The regional inventory finds recurring objects in a material region. A patch of pale packaging can be common around those objects but surprising near the center of one. The new check asks whether a patch looks familiar at its distance from the nearest detected center. It receives no product names or supplied locations.

We sample every fourth pixel within the learned region and measure color, saturation and fine texture in 9- and 25-pixel windows. Distance is divided by the estimated object radius and clipped at 1.8. Training uses every fourth healthy photo. Two models use the same 15 measurements.

- A neural classifier learns to distinguish healthy measurements from examples with noisy appearance or a distance borrowed from another patch. The appearance-only control sets distance to zero in training and testing.
- A memory of up to 50,000 healthy examples provides an approximate nearest-neighbor distance. This comparison triples the weight of normalized component distance.

Each model smooths its scores over five by five sample positions and must exceed its largest healthy validation response. The outline includes scores above both 35% of that validation limit and 25% of the current peak. These settings are engineered. An initial convolutional network trained on artificially altered image crops failed to recover any missed damage.

## Protecting inventory warnings

We require the expected number of detected components. Only empty predictions and predictions matching the learned region's pixel count qualify. Equal area is a proxy for the whole region and does not guarantee identical boundaries. If the learned mixture of components is outside the healthy range, we preserve the broad warning. Without this safeguard the first run on structural photo 024 would have lost nearly all its correct overlap, from 24,796 pixels to 243.

For an empty prediction we try the memory first and use the network if the memory abstains. For an eligible broad prediction we try the network first. The final variant also tries the memory when the network abstains on a broad prediction. This last change affected only structural photo 047 in seed 7. It narrowed 90,752 pixels to 1,288, retaining 522 of 2,391 annotated pixels. Better pooled overlap can still cost useful coverage.

## Breakfast box replay

Pairs show seeds 42 and 7. All Dice scores are percentages. A miss means zero overlap.

| Prediction | Logical Dice | Structural Dice | Mean structural Dice per photo | Structural misses |
|---|---:|---:|---:|---:|
| Previous | 86.106 / 82.405 | 72.628 / 63.229 | 31.571 / 28.932 | 45 / 45 |
| Network without distance | 85.370 / 79.975 | 70.832 / 58.039 | 31.571 / 28.932 | 45 / 45 |
| Network with distance | 86.127 / 82.427 | 74.692 / 64.995 | 32.889 / 30.664 | 44 / 43 |
| Memory with distance | 86.126 / 82.427 | 74.854 / 66.825 | 36.073 / 33.961 | 40 / 40 |
| Joint | 86.126 / 82.427 | 74.953 / 65.243 | 36.717 / 34.737 | 39 / 38 |
| Joint with fallback | 86.126 / 82.427 | 74.953 / 66.997 | 36.717 / 34.995 | 39 / 38 |

The final variant recovered logical photo 044 in both runs. Healthy alarms stayed at 0 and 2 out of 102. On structural photo 017 the new first-run outline covered 5,436 pixels including 4,436 correct pixels. Combined Dice reached 83.343% and 79.692%. The second run remains below 80%, and both runs fall short of the 85% structural target.

Only breakfast boxes qualified for this regional inventory check. Using benchmark failures to select features, safeguards and fallback rules makes this retrospective. Transfer to new products remains unproven.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_route "${roots[@]}" --relative-patch
python -m unittest discover -s tests -p 'test_site_relative_patch.py'
```

The replay reused the fitted upstream inventories and incoming predictions. Refitting the new stage from the original photos and locating components again reproduced the comparison counts. A further replay verified the fallback against those saved comparisons. All stages passed image class, annotation area and overlap bounds checks across 1,568 photos per seed. The other four products were unchanged. Across all five, mean combined Dice per defective photo was 69.688% and 70.040%.
