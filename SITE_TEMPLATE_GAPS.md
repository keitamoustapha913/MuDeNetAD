# Learning missing edges from recurring components

The [reflective insertion experiment](SITE_INSERT_SHAPES.md) still missed two broken parts in photos 023 and 029. Both looked enough like complete parts to pass an inventory check. We tested whether the network could find which section was missing even when it still counted the object.

## Method

The [template gap review](normal_parts/site_template_gaps.py) takes the same recurring regions discovered by the set completion pipeline. The healthy screw bag photos supplied four candidates per image and a median template 21 pixels across on the small working grid. We projected the centers back to the original photo and included a 10% margin around the template. This gave a sampling radius of 28 pixels.

We reused the [sector completion network](SITE_SECTOR_COMPLETION.md) with these centers. It learns by seeing healthy parts with randomly erased sections and predicting the missing directions. The review combines this prediction with measured contrast along the rim. It also checks for material bent inward. We estimate normal brightness and the inner and outer edges from healthy photos.

A missing section can lower a part's template match. We set the minimum match at the 90th percentile of the first surplus candidate on healthy training photos. Using the earlier 95th percentile left photo 018 unchanged and gave 84.236 / 82.193% structural Dice.

Sometimes a gap is only part of the damage. Where the profile already looks unusual we retain the whole rim. Otherwise, when an earlier warning covers more than the gap, we choose whichever outline is closer to its area on a logarithmic scale. A ratio against the gap alone expanded the warning on 025 too far at seed 7. Comparing both areas corrected it. Without the earlier area signal, pooled structural Dice reached 84.044 / 82.000%.

## Verification

A fresh fit and a replay using the prototype profiles and scores produced identical predicted area, reference area and overlap across all 341 bags in both runs. Ten damaged photos changed. Nine improved in each run. Pairs show seeds 42 and 7.

| Damaged photo | Previous Dice (%) | New Dice (%) |
|---|---:|---:|
| 016 | 22.22 / 22.22 | 76.24 / 75.94 |
| 018 | 55.63 / 55.63 | 70.06 / 70.06 |
| 019 | 76.04 / 69.46 | 83.63 / 83.63 |
| 023 | 0 / 0 | 87.00 / 87.00 |
| 025 | 71.53 / 65.84 | 76.70 / 75.88 |
| 027 | 78.02 / 74.87 | 80.25 / 80.25 |
| 028 | 78.46 / 78.46 | 75.25 / 75.25 |
| 029 | 0 / 0 | 82.43 / 82.59 |
| 032 | 58.26 / 63.57 | 85.98 / 85.88 |
| 039 | 59.55 / 58.45 | 79.67 / 79.67 |

On 028 the smaller outline excluded 95 of 437 annotated pixels. The previous warning covered all 437, with more excess area.

| Screw bag measure | Previous | With gap review |
|---|---:|---:|
| Logical Dice (%) | 92.103 / 91.240 | 92.103 / 91.240 |
| Structural Dice (%) | 83.568 / 81.482 | 84.318 / 82.273 |
| Mean structural Dice per damaged photo (%) | 71.905 / 71.218 | 75.533 / 74.970 |
| Combined Dice (%) | 91.934 / 91.074 | 91.949 / 91.090 |
| Damaged photos with overlap out of 82 | 76 / 76 | 78 / 78 |
| Healthy alarms out of 122 | 1 / 5 | 1 / 5 |

## Five products

Only screw bags used the template route. We checked reference pixel counts and combined the new predictions with the unchanged four collections from the previous audit.

| All 1,568 photos | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 88.769% | 88.689% |
| Pooled structural Dice | 86.753% | 85.880% |
| Pooled combined Dice | 88.570% | 88.418% |
| Mean combined Dice per defective photo | 68.524% | 68.329% |
| Structural misses out of 432 | 113 | 114 |

Both runs pass 14 of 15 pooled product targets. Screw bag structural Dice remains below 85%. The centers and scale come from healthy data, while radial sampling, synthetic erasures, acceptance thresholds and the choice of outlines remain engineered. Benchmark feedback informed these choices. Transfer to unseen products remains unverified.

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --template-gaps "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

Use `--insert-shapes` for the preceding configuration.
