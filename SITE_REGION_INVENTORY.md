# When a learned material region contains countable objects

The [material code detector](SITE_MATERIAL_CODES.md) could identify recurring compartments from the texture and color of normal photos. It still missed a change in the number or type of items inside a compartment. The greatest localization error was in breakfast-box logical photos 052 through 070. Together those 19 photos accounted for 1.15 / 1.08 million incorrectly marked or missed pixels for seeds 42 / 7. A shortage of one item could trigger a warning covering the whole compartment.

## Finding an inventory inside a region

We first run the shared model on healthy examples, trying fixed sites, mobile parts and then stable materials. Only the last route can enable this additional experiment. No category names or supplied compartment boundaries enter the fit.

* Remove narrow connections between learned material regions using a five-cell elliptical opening. Five grid strides span roughly the larger texture window. Keep the original region if the opening erases it. A thin spur in the second fit had caused the appearance of one compartment to affect the statistics of its neighbor.
* Refit the normal feature distributions and class disagreement limits in the cleaned regions. Reuse the [landmark network](SITE_CROWD.md) to discover candidate centers and a recurring count from healthy photographs. Require a clear validation gap between the last expected response and spare responses, and a majority of healthy training centers inside one discovered region.
* Fit the [appearance grouping network](SITE_ASSORTMENT.md) on the detected objects. Retain the fit when the learned split is nontrivial, at least 95% of validation sets have the expected mix and training on shuffled sets gives lower agreement. If any selection check fails, keep the original material model.

## Choosing an outline

A low count alone can mean that the center detector failed. For a shortage, require the material model to flag the same region. Match visible objects to healthy layouts, retain the 20 closest layouts and mark positions supported by at least five missing-object estimates. A confirmed excess uses the earlier appearance verification and enclosing outline. A correct count can still have the wrong mix. If all centers fall inside the learned region and the summed membership error exceeds every healthy training and validation error, include that region even when a smaller warning exists.

These decisions retain warnings in other compartments. The neural networks learn the regions, centers and grouping. The filters, priority rules, two-group assumption, matching and mask construction remain engineered. The test benchmark informed the experimental choices.

## Fresh logical evaluation on breakfast boxes

The shared detector selected the learned inventory inside the material model at both seeds. Pairs below show 42 / 7. A hit means at least one annotated pixel overlapped the prediction. Pooled Dice includes all 102 good test photos. Mean Dice weights each of the 83 logical photos equally.

| Method | Logical hits | Mean logical Dice | Pooled logical Dice |
|---|---:|---:|---:|
| [Initial adaptive materials](SITE_MATERIAL_CODES.md) | 72 / 71 | 68.09 / 61.25% | 75.42 / 70.18% |
| Cleaned material regions | 71 / 72 | 66.89 / 65.34% | 74.12 / 73.90% |
| Also check count and localize gaps | 73 / 74 | 72.25 / 71.34% | 80.15 / 80.18% |
| Also check the mix of items | 79 / 76 | 79.56 / 75.06% | 86.11 / 83.03% |

All rows raised zero healthy alarms and 34 alarms on the 90 structurally damaged photos. The latter count does not measure overlap with damage. Cleaning the regions alone had mixed results. Within the cleaned regions, checking the count improved pooled logical Dice by over six percentage points at both seeds. Checking which items occurred together recovered another six and two logical cases. Both runs passed 80% pooled logical Dice. Neither reached 80% mean per photo.

The optional pattern check reuses the [appearance network](SITE_PRESENCE.md) on the learned interiors. In an otherwise empty prediction, a learned appearance must have less than half its minimum healthy mean probability and less than half its minimum healthy neighborhood peak. Both tests must concern the same appearance. The strongest qualifying region supplies the outline.

## Checking for a missing appearance

The shared run with `--patterns --presence` refitted both starts from healthy images. The comparison below holds the region model fixed within each run. "Overlap" means at least one correctly marked pixel on a logical photograph.

| Seed | Method | Overlap | Pooled logical Dice | Mean logical Dice per photo |
|---|---|---:|---:|---:|
| 42 | Region mixture | 79/83 | 86.106% | 79.555% |
| 42 | With patterns | 81/83 | 86.994% | 81.736% |
| 7 | Region mixture | 76/83 | 83.030% | 75.055% |
| 7 | With patterns | 78/83 | 83.958% | 77.181% |

The pattern check recovered two logical photos per start. Healthy alarms stayed at 0/102 and structural alarms at 34/90. Only one start exceeded 80% mean logical Dice per photo. The improvement on these boxes does not establish performance on unseen products or on physical damage.

## Reproduction

```bash
python -m normal_parts.site_mobile_material_check "$BREAKFAST" --nested
python -m normal_parts.site_mobile_material_check "$BREAKFAST" --patterns
python -m normal_parts.site_mobile_material_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --patterns --presence
python -m unittest tests.test_site_region_inventory tests.test_site_material_codes tests.test_site_mobile_material
```

The last evaluation command uses `Inventory.learn(train, validation, seed, patterns=True, presence=True)` unchanged for each collection. It fits the [presence checks](SITE_MOBILE_MATERIAL.md) when mobile parts are discovered and the pattern check when a regional inventory qualifies. A return value of `None` is an abstention.
