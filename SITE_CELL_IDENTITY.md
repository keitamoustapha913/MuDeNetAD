# Recognizing the entire part when its color changes

The [reconstruction review](SITE_CELL_RECONSTRUCTION.md) handles damage to moving components. On eight pushpin photos an unfamiliar color exposed a different problem. The detector usually highlighted the plastic body and omitted the metal point. On two dark pins it also omitted part of the body. The annotations cover the whole object.

## What the network learns

The [identity check](normal_parts/site_cell_identity.py) asks whether an object with an unexpected color still has the shape of an ordinary component.

We reuse the normal foreground model and align ordinary objects by their long axis. We extract examples from every tenth healthy training tray. We preserve brightness and color strength while discarding which color channel dominates. During training we copy four strips between positions along the object. A small convolutional network learns to distinguish intact arrangements from these edits. It also sees random contrast changes and noise. The acceptance threshold is the second percentile of scores from aligned healthy validation components.

At inference, only an existing foreign material warning can trigger the check. We search the learned silhouettes at different angles and positions. The score combines image contrast above the normal background, overlap with the original warning and evidence of the thin extension. We rotate the winning crop into the training orientation. If the classifier accepts it, we use the full silhouette and its extension. Otherwise the previous warning stands.

The network learns the decision to use a shape. The rotation search, feature scaling, silhouette thresholds, crop proportions and margin are engineered. We inspected test failures during development. These results describe the current benchmark and require blind verification.

## Pushpin results

Pairs show seeds 42 and 7. The middle column forces the fitted shape onto every eligible foreign material warning, without consulting the network.

| Metric | Previous | Always apply shape | With classifier |
|---|---:|---:|---:|
| Logical Dice | 91.545 / 91.168% | 91.545 / 91.168% | 91.545 / 91.168% |
| Structural Dice | 80.956 / 80.157% | 80.027 / 79.027% | 83.318 / 82.378% |
| Combined Dice | 91.370 / 90.988% | 91.353 / 90.969% | 91.406 / 91.022% |
| Mean structural Dice per damaged photo | 74.527 / 71.419% | 74.397 / 71.231% | 75.593 / 72.419% |

The network accepted eight of twelve candidates in both runs. All eight improved. Unconditional projection reduced Dice on the other four photos (050, 056, 058 and 059). The classifier preserved those predictions. Removing any one damaged photo left a minimum structural gain of 1.89 and 1.72 percentage points.

The new outlines covered 27,827 and 26,856 of 32,867 annotated structural pixels. No logical or healthy prediction changed. The new check refines existing warnings, so five and eight damaged photos still had zero overlap.

## Five-product standalone results

| Metric | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 88.665% | 88.584% |
| Pooled structural Dice | 86.267% | 85.152% |
| Pooled combined Dice | 88.429% | 88.266% |
| Mean combined Dice per defective photo | 66.768% | 66.389% |

Thirteen of 15 product-level targets pass. Pushpins and screw bags remain below 85% structural Dice.

## Verification

We reloaded the pushpin photos and ran the cell and color stages with existing discovery inputs. A separate classifier fit using cached foreground models and independent candidate reconstruction reproduced all 310 rows of predicted area, reference area and overlap per seed. We checked reference areas on all 1,568 photos, retaining the previous evaluation for the other four products. The complete five-product pipeline was not retrained.

For a full evaluation, set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --cell-identity "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```
