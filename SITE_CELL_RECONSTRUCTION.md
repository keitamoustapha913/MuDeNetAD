# Finding a broken component from its surviving end

The [extension classifier](SITE_CELL_EXTENSIONS.md) could find bent tips, but several broken pushpins still had enough plastic to pass the area check. A missing end also moves the center of the visible plastic toward the intact end. Placing an intact outline at that shifted center puts part of the predicted damage in the wrong place.

## What changed

We reuse the average silhouette and the narrow extension learned from aligned healthy objects. The width profile of the silhouette must have two broad ends with a narrower middle. In these runs the peaks were 36 pixels apart. This distance comes from the images.

For each candidate, measure the widths along its longest axis. A divider can hide one end of a healthy object, so a narrow end alone is insufficient. We also require the surviving broad end to be unusually close to the visible center. Normal validation examples limit how large this distance can be.

Place the learned silhouette using the surviving peak as the anchor. Its width and the remaining area help decide which end survived. Project the missing portion back onto the photograph, including the thin extension when it belongs on that side.

We skip ambiguous cases with multiple candidates. We also keep the previous prediction if almost the entire reconstruction falls outside the learned compartment. This avoided a regression at a tray divider. A first integrated replay replaced a correct stain detection with an unrelated shape estimate in the second run. Color and foreign material alarms now take priority.

This is an optional geometric check on learned components. The two-ended shape assumption, ratios, choice of anchor and alarm priorities are hand-designed. The template and validation limits use healthy photos. We examined test failures while developing the method, so the results measure a familiar benchmark. Generalization to new products remains untested.

## Pushpin results

Pairs show seeds 42 and 7 on the same 310 photos.

| Metric | Before | With reconstruction |
|---|---:|---:|
| Pooled logical Dice | 91.545 / 91.168% | 91.545 / 91.168% |
| Pooled structural Dice | 78.764 / 77.052% | 80.956 / 80.157% |
| Pooled combined Dice | 91.343 / 90.949% | 91.370 / 90.988% |
| Mean structural Dice per damaged photo | 69.254 / 63.979% | 74.527 / 71.419% |
| Damaged photos with overlap out of 81 | 71 / 65 | 76 / 73 |
| Predicted structural pixels | 29,758 / 28,136 | 32,593 / 31,352 |
| Overlap with 32,867 annotated pixels | 24,663 / 23,502 | 26,497 / 25,738 |

Each run changed ten damaged photos. No individual Dice score fell. The 138 healthy photos and 91 logical cases retained identical pixel counts. Five and eight damaged photos still had zero overlap.

## Five-product standalone results

| Metric | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 88.440% | 88.376% |
| Pooled structural Dice | 84.855% | 83.697% |
| Pooled combined Dice | 88.128% | 87.958% |
| Mean combined Dice per defective photo | 64.901% | 64.370% |

Thirteen of 15 pooled targets pass. Pushpins and screw bags still fall short of 85% structural Dice. Across all five products the runs missed 134 and 138 of 432 damaged products. Healthy alarms remained at 10 and 14 of 575.

## Verification

We reloaded the pushpin images, reused the discovered group and reran the cell and chromatic checks for both seeds. Repeating reconstruction with the cached templates and independently counting predicted, reference and overlapping pixels reproduced all 310 rows per run. We checked reference counts on all 1,568 photos and carried over the other four products from the [scene review](SITE_SCENE_REVIEW.md). This was a targeted replay. We did not retrain the entire five-product pipeline.

For a full run, set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --cell-reconstruction "${roots[@]}"
python -m unittest discover -s tests -p 'test_site_cell*.py' -q
python -m unittest discover -s tests -p 'test_site*completion*.py' -q
```
