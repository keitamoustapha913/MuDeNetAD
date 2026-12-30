# How a blocked opening can hide a whole part

After the [exterior patch review](SITE_EXTERIOR_PATCH.md), two individual mistakes dominated the structural results. In the first run, 133,930 pixels were highlighted for a 471-pixel blockage. In the second, 132,896 pixels were highlighted for a 527-pixel discoloration. Each warning alone covered almost as many pixels as the 148,078 annotated damage pixels across all 82 damaged bags.

## Separating presence from appearance

The existing contrast detector found a 23 × 23 pattern that recurred four times in healthy half-resolution images. On damaged photo 074 the blocked part did not appear among the nine strongest matching candidates. Asking the [opening predictor](SITE_COMPACT_CORE.md) to review those candidates alone could never recover that location.

The [new search](normal_parts/site_outer_match.py) uses a wider crop around the original healthy candidates. The central dark area of the median crop defines an opening. We exclude that area from normalized correlation, allowing the rest of the part to match even when the center looks unfamiliar. We require a stronger match than the strongest fifth candidate on healthy training and validation images. In these runs the cutoff was 0.6675 and the blocked part ranked third at 0.7123.

One network estimates presence from the surrounding pixels. Another reconstructs the inner portion from the rest of the crop. A positive presence score and unusually high excess brightness inside the part trigger a warning over its learned opening. At both seeds this changed only photo 074. The new warning covered 469 of 471 annotated pixels with 692 predicted pixels.

Separately, the [unseen color check](SITE_COLOR_DENSITY.md) can replace a broad warning or inspect all predictions. The wider review can start warnings when the inventory was correct. It replaced the 132,896-pixel warning on photo 056 with 666 pixels, including 411 of the 527 annotated pixels. The reduced area also cost 41 correctly highlighted pixels. This check is statistical. Neither a product name nor an opening coordinate is supplied.

## Screw-bag replay

Each pair gives seeds 42 and 7. Pooled scores include healthy false positives. A hit requires at least one pixel of overlap.

| Review | Structural Dice (%) | Mean per damaged photo (%) | Hits out of 82 | Combined Dice (%) |
|---|---:|---:|---:|---:|
| Incoming | 18.222 / 17.809 | 24.009 / 21.306 | 38 / 35 | 91.266 / 87.410 |
| Masked search and opening prediction | 24.442 / 17.968 | 24.989 / 22.289 | 38 / 36 | 92.115 / 87.417 |
| Also check color on broad predictions | 24.442 / 24.018 | 24.989 / 24.003 | 38 / 36 | 92.115 / 88.303 |
| Check color on every inventory image | 28.828 / 27.224 | 32.693 / 31.396 | 44 / 43 | 92.372 / 88.477 |

Logical Dice stayed at 93.742 / 89.839% and healthy alarms at 6 / 5 of 122. The largest remaining error in the first run was a foreign object on photo 061. The predicted area covered 13,036 pixels and missed every one of the 11,782 annotated pixels. The second run covered 1,514 of them.

## Reproduction

The refitted stage reproduced all three pixel counts for every policy on every bag against the in-memory prototype at both seeds. The [five-product replay](FIVE_PRODUCT_PROGRESS.md#latest-experimental-results-with-learned-layouts) retains the prior counts outside the qualifying inventory. The shape assumption, crop expansion and decision rules are engineered. Test feedback informed development and these results need independent evaluation.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.site_inventory_route --outer-match \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{splicing_connectors,pushpins}
```
