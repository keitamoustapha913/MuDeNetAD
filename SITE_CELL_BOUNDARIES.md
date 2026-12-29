# Predicting which compartment boundaries are missing

The [preceding detector](SITE_SURFACE_DISRUPTION.md) missed 18 logical cases at seed 42. Thirteen were pushpin trays with one or more missing dividers. All pins could still be present, so learning the normal amount of foreground in each compartment did not resolve the problem.

## Learning the relationships

The [boundary review](normal_parts/site_cell_boundaries.py) starts from the compartments discovered in healthy photos. It looks for neighboring regions whose facing sides overlap. This gave 15 cells and 22 possible boundaries on pushpin trays without supplying either count. It needs at least two boundaries to use one as context for another.

We reused the [earlier reconstruction network](SITE_DIVIDER_CONTEXT.md). That experiment required an upstream detector to identify a missing divider first. The new review uses the network's predictions both to detect missing dividers and to outline them.

1. For each boundary, measure brightness across a strip at four positions along its length. Retain the original values and a normalized copy.
2. Train a network to reconstruct randomly hidden profiles from the other profiles in healthy trays.
3. Hide each boundary in turn. Measure how well the observed brightness follows the predicted profile. A flat strip has zero slope, even if the whole strip is bright.
4. Use the median slope across the four sections. We require positive agreement throughout healthy training and validation. We flag a boundary when its agreement falls below half the weakest healthy match.
5. Hide all suspected missing boundaries at once, reconstruct them from the remaining context, and project the predicted outlines onto the image. Only empty predictions can change.

Using each boundary's own minimum healthy slope directly as a cutoff flagged five healthy trays at seed 42 and three at seed 7. The shared midpoint between zero and the weakest healthy response left all 138 healthy trays clear. We inspected benchmark errors during development. The adjacency rules, brightness profiles, threshold and mask geometry remain engineered.

## Does context help?

We hid each boundary in each of the 69 healthy validation trays. Lower mean squared error is better.

| Profile source | Seed 42 | Seed 7 |
|---|---:|---:|
| Median training profile | 0.05400 | 0.05400 |
| Context from a different tray | 0.10886 | 0.09826 |
| Context from the same tray | 0.02270 | 0.02013 |

For the 13 missing-divider photos, keeping the alarms fixed and drawing the median healthy profile gave 70.67% mean Dice. Predicting the outline from the actual tray raised this to 84.55 / 84.43%.

## Rotation diagnostic

The first diagnostic rotated all tray photos clockwise by 90 degrees, repeated discovery and training, and rotated predictions back. It missed every divider. Discovery counted 15 compartments in individual photos, but combining their masks at 50% occupancy merged some neighbors into just 13 regions.

The new review checks whether the combined mask agrees with the learned count. When it contains too few regions, it raises the occupancy threshold in five percentage point increments up to 75%. Earlier modes retain the original behavior. At 55% the rotated layout recovered 15 compartments and 22 interfaces. The standalone review recovered all 13 missing-divider photos at both seeds with mean Dice of 82.81 / 85.46% and no other alarms. This tests orientation on familiar photos. It does not demonstrate transfer to an unseen product.

## Pushpin results

| Measure | Before, seeds 42 / 7 | After, seeds 42 / 7 |
|---|---:|---:|
| Logical photos with overlap out of 91 | 78 / 78 | 91 / 91 |
| Pooled logical Dice (%) | 91.545 / 91.168 | 91.854 / 91.480 |
| Mean logical Dice per defective photo (%) | 73.439 / 72.080 | 85.518 / 84.141 |
| Pooled structural Dice (%) | 85.745 / 85.466 | 85.745 / 85.466 |
| Pooled combined Dice (%) | 91.447 / 91.073 | 91.751 / 91.380 |
| Mean combined Dice per defective photo (%) | 75.875 / 75.124 | 82.266 / 81.505 |

## Five-product replay

We refitted the boundary check from source images for each collection, with earlier stages represented by their recorded per-photo counts. Only pushpins supplied enough interfaces to fit the reconstruction network. The results matched the prototype across all 1,568 photos, with only the 13 missing-divider rows changed.

| Measure | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice (%) | 89.255 | 89.189 |
| Pooled structural Dice (%) | 87.299 | 86.433 |
| Pooled combined Dice (%) | 89.061 | 88.912 |
| Mean logical Dice per defective photo (%) | 80.587 | 80.534 |
| Mean structural Dice per damaged photo (%) | 65.641 | 64.858 |
| Mean combined Dice per defective photo (%) | 74.085 | 73.714 |
| Logical misses out of 561 | 5 | 6 |
| Structural misses out of 432 | 71 | 74 |
| Healthy alarms out of 575 | 0 | 0 |

All 15 pooled targets still pass at both seeds. The mean across individual logical cases also exceeds 80% in the combined benchmark. Individual categories still have weaker results, particularly structural defects in breakfast boxes and connectors.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --cell-boundaries "${roots[@]}"
python -m normal_parts.site_cell_boundaries_check "${roots[4]}" --rotate
python -m unittest discover -s tests -p 'test_site*.py' -q
```

Use `--surface-disruption` for the preceding configuration.
