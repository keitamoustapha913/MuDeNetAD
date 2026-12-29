# Reconstructing the edge of a torn package

After the [coating review](SITE_SURFACE_COATING.md), three of the eight largest remaining screw bag errors involved torn edges. Fitting straight lines to the observed sides underestimated how far the intact package extended on photos 007 and 009. The old opening check missed 012 entirely. A dark patch inside healthy validation photo 030 set a cutoff of 153 pixels. The tear in 012 had only 100 dark pixels deep inside the fitted outline.

## What the network learns

The [edge model](normal_parts/site_edge_completion.py) traces the largest connected silhouette in a healthy photo. It samples each of four sides in 128 places and drops five samples at either end to reduce corner ambiguity. The same small network learns from all four orientations. Its inputs are a side with an artificial indentation and the opposite side from the same package. It predicts the original side. A quarter of each training batch stays intact.

We tested whether the network used the opposite side. On all 240 sides of the 60 healthy validation photos, we added triangular indentations with depth 20 pixels and half-width 14% of the sampled span. The centers cycled through 10%, 30%, 50%, 70% and 90% in top, bottom, left, right order. We measured mean absolute error at altered samples in the clipped training representation.

| Input | Seed 42 | Seed 7 |
|---|---:|---:|
| Uncorrected indentation | 10.36 px | 10.36 px |
| Reconstructed with opposite sides shifted by two photos | 2.03 px | 2.06 px |
| Reconstructed with matching opposite sides | 1.35 px | 1.28 px |

This controlled comparison suggests that the network uses information from elsewhere on the package. Artificial gaps are simpler than real tears.

## How a warning changes

The original opening detector supplies a candidate. The new review requires dark pixels inside the reconstructed outline. To extend an existing warning, the candidate must exceed the largest deep opening in the healthy training and validation photos and stop short of the predicted edge.

For an unmarked photo we measure the sharpest inward bend along the affected side. The product of bend and opening area must exceed the maximum for healthy openings near an edge. This separates the decision from dark patches far inside the bag and helps distinguish a sharp tear from a smooth fold. The final outline follows connected dark material within 14 pixels of the initial estimate. The four-side representation, calibration rules and growth limits are engineered.

## Measured effects

We compared the same 341 bags before and after the review. Pairs show seeds 42 and 7.

| Measure | Previous | With edge completion |
|---|---:|---:|
| Logical Dice | 92.103 / 91.240% | 92.103 / 91.240% |
| Structural Dice | 79.122 / 76.134% | 80.766 / 77.762% |
| Mean structural Dice per damaged photo | 66.610 / 65.798% | 68.214 / 67.410% |
| Combined Dice | 91.859 / 90.970% | 91.887 / 90.998% |
| Damaged photos with overlap out of 82 | 72 / 73 | 73 / 74 |
| Healthy alarms out of 122 | 1 / 5 | 1 / 5 |

Only four photos changed. All improved in both runs.

| Damaged photo | Previous Dice | New Dice |
|---|---:|---:|
| 002 | 85.539% | 89.428 / 90.184% |
| 007 | 64.064% | 82.104 / 82.799% |
| 009 | 71.378% | 90.363 / 90.174% |
| 012 | 0% | 90.618 / 90.079% |

Replacing the neural distance estimate with the original straight-line fit while keeping the new review rules recovered 012 too. It reached 79.860% and 76.868% structural Dice. The learned outline therefore contributed about 0.9 percentage points in each run beyond that comparison.

## Five-product verification

We retrained the edge networks and reloaded all screw bag images for a second evaluation. Predicted area, reference area and overlap matched the in-memory replay for every bag and seed. The new stage runs only on the template route. We reused the preceding predictions for the four other routes and recomputed metrics over all 1,568 photos.

| All five products | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 88.769% | 88.689% |
| Pooled structural Dice | 86.546% | 85.599% |
| Pooled combined Dice | 88.550% | 88.390% |
| Mean combined Dice per defective photo | 67.919% | 67.704% |
| Structural misses out of 432 | 118 | 118 |

Screw bag structural Dice remains below 85% in both runs. Fourteen of 15 pooled product targets pass. These are retrospective benchmark results. We examined failures while developing the method, and blind generalization remains untested.

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --edge-completion "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

Use `--surface-coating` for the preceding configuration.
