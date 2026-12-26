# What remains after accounting for the expected parts?

An extra object can lie between several healthy components. In screw-bag photo 068 the earlier inventory check found 1,562 of 4,985 marked pixels. We tested whether learning the appearance of the remaining space could reveal the rest.

The [inventory model](INVENTORY_TEXTURE.md) estimates which pixels belong to known objects. We excluded regions covered by either the projected outlines or the segmentation network. From each normal training photograph we sampled 512 patches in the remaining interior. We fitted the same [neural density model](PATCH_DENSITY.md) previously used for color and texture. This time the training distribution describes background around moving parts.

We grouped neighboring unusual patches, requiring the sum of their excess scores to exceed the largest sum on normal validation images. We drew a convex hull around the strongest group. We compared keeping that entire hull with excluding pixels covered by the inventory. We tested fallback on silent photographs, expanding an overlapping warning, requiring half the smaller area in common and replacing the original warning. The experiment used 341 verified [trimmed detector](BOUNDED_GROWTH.md) predictions at each training start.

| Patch cutoff and policy | Structural Dice at 42 | Structural Dice at 7 |
|---|---:|---:|
| Unchanged | 73.27% | 76.80% |
| 95th percentile, fallback, full hull | 69.48% | 76.80% |
| 95th percentile, fallback, exclude known objects | 71.17% | 76.80% |
| 99th percentile, half overlap, exclude known objects | 66.72% | 70.00% |
| 99.5th percentile, half overlap, exclude known objects | 69.04% | 72.09% |

On photo 067 the 95th-percentile fallback at start 42 recovered 3,548 of 4,957 defective pixels, yet the warning covered 18,229 pixels even after excluding expected objects. Filling the space between isolated patches can include a great deal of healthy background. On photo 068 the strictest cutoff produced no qualifying region at either start. We excluded this approach from the shared inspector.

## Reproduction

Run `python -m normal_parts.residual_density SEED ROOT CACHE OUTPUT` at 42 and 7 with the [trimmed mask cache](PATCH_DENSITY.md). Group the reports by seed in `normal_parts_residual_density.json.xz`. Run `python -m normal_parts.residual_density_results` for all comparisons and `python -m unittest tests.test_residual_density tests.test_patch_density` for the focused checks.
