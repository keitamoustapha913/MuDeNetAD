# Outlining a color change around moving parts

A bottle can have the right labels and an unusual liquid color. Some earlier warnings covered the fruit picture and missed liquid beside it. On damaged bottle 056 in seed 42, only 32,603 of 39,549 marked pixels were covered. Excluding the two independently located labels and filling the exposed material raised that to 36,776 pixels.

## What the model learns

The [earlier print experiment](SITE_IMPRINT.md) estimated one label frame from the edges of aligned healthy patches. We now estimate a frame for each tracked part. Across normal appearance groups we identify pixels whose colors vary between groups. This estimates where a change of material can be visible.

A small neural network decides whether to redraw a warning. Training examples mix a fraction of healthy pixels with another group's expected appearance. Unchanged samples, darkened regions and small substitutions teach the network when to leave the existing outline alone. Including small substitutions corrected two overly broad revisions in seed 7. We use 335 healthy photos as the training pool, sampling every third photo for the classifier, and 54 healthy validation photos to set score limits.

The network sees three measurements of color disagreement and missing material. It has no product name or fixed label coordinates. The input features, simulated changes, match requirements, size limits and outline construction are engineered. The outline follows the previous warning along the material's long axis, extends to nearby ends and excludes the tracked frames. It cannot recover an empty prediction.

## Bottle replay

Each pair gives seeds 42 and 7. The distance comparison uses the same outline and requires twice the largest healthy validation distance.

| Method | Structural Dice (%) | Mean per damaged photo (%) |
|---|---:|---:|
| Previous print check | 83.01 / 83.12 | 73.50 / 73.52 |
| Distance check | 86.01 / 86.25 | 74.09 / 74.15 |
| Neural check | 86.03 / 86.28 | 74.11 / 74.17 |

Most of the gain comes from the outline shared by both checks. The neural check improved all 12 changed photos in each run. All healthy and logical predictions stayed identical. Four of 94 damaged photos still had zero overlap in each run. Removing any one photo left pooled bottle structural Dice at or above 85.23% and 85.50%, respectively.

| Seed | Annotated pixels | Correct pixels before → after | Predicted pixels before → after |
|---|---:|---:|---:|
| 42 | 493,257 | 414,936 → 427,863 | 506,431 → 501,417 |
| 7 | 493,257 | 416,805 → 429,857 | 509,609 → 503,214 |

The structural totals include false alarms on healthy photos. Repeating the new fit with each seed reproduced its weights, limits and both output masks on all 330 bottle photos. This replay used cached upstream predictions and retained earlier counts for the other four products. Test errors informed development. Independent evaluation remains necessary.

## Reproduction

To run the entire pipeline from the five extracted dataset roots, use

```bash
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --blend
```

Compare `imprint_damage`, `blend_distance` and `blend_neural`. The [progress report](FIVE_PRODUCT_PROGRESS.md) distinguishes these standalone results from the hybrid detector.
