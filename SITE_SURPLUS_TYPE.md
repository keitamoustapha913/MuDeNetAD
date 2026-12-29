# Which parts are present in excess?

The [occlusion experiment](SITE_OCCLUSION.md) had at least one correct pixel on every logical screw bag. Yet mean logical Dice was 75.39% and 76.49%. Twelve photos shared a specific error. When five compact parts appeared instead of the usual four, the inventory check drew a filled disk on every candidate. It marked the correctly counted type and filled the holes in the parts.

## Learning which type to mark

The optional `--surplus-type` check reuses the [component network](normal_parts/site_correspond.py) trained on healthy sets. Project its representations along their largest direction of variation and split them at the center. Count the two groups in each healthy image. The most common split must occur on at least 95% of both training and validation photos.

The model discovered two of each type. It recovered this split on 353 and 355 of 360 training bags and 60 and 59 of 60 validation bags. The procedure takes the median grayscale crop of each type and applies Otsu's threshold to obtain its footprint. No names, coordinates, hole radii or target counts are supplied.

For a surplus, check that the original all-candidate mask is still present. Count each type and mark every member of an overrepresented type using its learned footprint. Preserve other predictions, mixed deficits and cases where the closest centers are below the first percentile of healthy training separations. This guard kept a spurious fifth detection between two screws from worsening photo 028 at seed 7. We examined that failure during development. The two-way projection, stability requirement, spacing cutoff and assumption of brighter parts are engineered choices.

## Separate contributions

Mean Dice on the same twelve revised logical photos, in percent.

| Marked parts | Outline | Seed 42 | Seed 7 |
|---|---|---:|---:|
| All candidates | Disk | 33.57 | 33.57 |
| Surplus type only | Disk | 43.75 | 43.75 |
| All candidates | Learned type footprint | 67.62 | 67.67 |
| Surplus type only | Learned type footprint | 88.13 | 88.20 |

Both decisions helped. The network cannot identify which of three visually interchangeable parts was added last. The prediction covers all three members of the surplus type.

In a separate control we refitted the component encoder from the same crops, projecting over all training embeddings. With intact groups it recovered the two-plus-two split on 353 and 354 training bags. Shuffling membership during training reduced those counts to 340 and 347. Visual differences alone still carry information. The control uses all training embeddings for the projection while the deployed check uses the stored reference bank.

## Verification

The [paired counts](site_surplus_type_counts.csv) differ from the [previous counts](site_occlusion_counts.csv) on exactly twelve logical images per seed. All twelve improved. No healthy or structural mask changed. Refitting the compact detector, encoder, type split and footprints independently reproduced all 341 final masks at both seeds using the same previous predictions. This verifies the replacement stage separately. The complete pipeline was last rerun on bags through the preceding occlusion check.

| Screw bag measurement | Before, seeds 42 / 7 | After, seeds 42 / 7 |
|---|---:|---:|
| Mean logical Dice | 75.39 / 76.49% | 80.17 / 81.27% |
| Pooled logical Dice | 89.111 / 90.352% | 89.535 / 90.744% |
| Mean combined Dice | 75.90 / 76.50% | 78.89 / 79.49% |
| Pooled combined Dice | 89.035 / 90.257% | 89.450 / 90.641% |

Run the [shared command](SITE_INVENTORY_TOTALS.md#reproduction) with and without `--surplus-type`. Other products retain their preceding evaluations. These are development results. In particular, logical photo 066 still scores only 0.27% Dice at seed 42 despite having some overlap.
