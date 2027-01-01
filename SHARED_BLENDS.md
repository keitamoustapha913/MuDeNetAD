# Learning which mixtures belong in each region

Two training runs of the [previous shared inspector](SHARED_RIMLOSS.md) scored 54.144% and 13.772% logical Dice on breakfast boxes. The [regional network](SHARED_TALLY.md) already showed this gap before later checks were added. Its image ranking was similar across seeds, with logical image AUROC of 88.625% and 88.826%. Ranking a box as unusual did not reliably tell the network which pixels to mark.

A tray can contain many pieces of food in different places every time. We tested whether learning **where a mix of appearances recurs** could make the prediction more stable. A missing ingredient changes the distribution of colors and textures even when the remaining material is completely normal.

## Learning without compartment coordinates

Each collection contributes its first 96 healthy training images to a new local network. This is normal-only adaptation. The previous network trained on the other four products remains available as part of the fallback detector.

1. Resize an image to 160 by 128. For every location measure smoothed color, the red minus blue difference, and brightness and contrast at three scales. Standardize the ten measurements using the training collection.
2. Train a small neural network with two hidden layers of 48 units to assign one of twelve possible visual roles. Every update samples 256 locations in twelve photos. The first six estimate the typical roles at those positions. The other six reward the network for predicting the same roles there more often than one would expect from their overall frequency. The network gets appearance features only. It receives no coordinates or ingredient names.
3. Average the role probabilities across healthy photos. Keep connected regions above 35% probability after a seven by seven opening removes narrow connections. Each region must occupy at least 7% of the image and half of its bounding rectangle. Three large regions survived in both breakfast-box runs. Twelve possible roles did not force a particular number of regions.
4. Represent each region by the average sine and cosine of 64 fixed random projections of its standardized features. These random Fourier features compare distributions without requiring individual pieces to remain in place. Compare each region to the five closest training examples for that region. Flag it if the mean distance exceeds 1.5 times the largest healthy validation distance.
5. Expand flagged regions by six grid cells to include their transition edges. When a region triggers, use this mask. Otherwise use the previous prediction.

## When is a mixture a useful model?

Blindly preferring this result on bottles dropped logical Dice from 49.148 / 53.012% to 45.026 / 42.542%. A large region alone does not establish that its contents can move freely.

For each discovered interior region we compare three measurements in the original color scale, after resizing. Each is averaged over color channels.

* **Local variation** averages the standard deviation at each position across photos.
* **Fixed structure** measures how much the average photo varies across positions.
* **Overall shifts** measure how much the region's average color changes across photos.

We require at least two interior regions where local variation exceeds one intensity level, five times fixed structure and three times overall shifts. This admits loose mixtures where the average appearance is stable but individual locations vary considerably. The requirement gates the collection. All discovered regions then participate in prediction. A textured backdrop can also pass the variation check, so regions touching the image edge cannot establish eligibility. The thresholds, expansion and eligibility rules remain engineered. Benchmark failures influenced development.

## Breakfast-box results

Each pair lists seeds 42 and 7. Both use the same test photos.

| Measurement | Previous | Material regions alone | Prefer material alarms with fallback |
|---|---:|---:|---:|
| Logical Dice | 54.144 / 13.772% | 75.017 / 75.750% | 75.304 / 75.668% |
| Structural Dice | 6.415 / 5.630% | 54.252 / 54.809% | 55.134 / 55.210% |
| Combined Dice | 45.451 / 11.882% | 70.342 / 70.806% | 70.761 / 70.848% |
| Logical photos with overlap out of 83 | 45 / 38 | 54 / 56 | 57 / 58 |
| Damaged photos with overlap out of 90 | 17 / 14 | 15 / 17 | 26 / 26 |
| Healthy alarms out of 102 | 1 / 3 | 0 / 0 | 1 / 3 |

The logical Dice gap shrank from 40.372 to 0.364 percentage points. These are two seeds on one benchmark. The experiment changes the representation, training objective relative to the old outline predictor, and decision rules together. It cannot attribute the improvement to normalization alone.

Both runs still missed every damaged pixel on 64 of 90 breakfast boxes. Mean structural Dice per damaged photo was only 17.462 / 16.601%. A whole-region warning can cover a large missing area but gives an imprecise outline for a small damaged object. All three breakfast-box targets remain open in this research line.

## Five-product results after selection

Only breakfast boxes qualified in either run. Including the image border would have admitted connectors and reduced their combined Dice to 25.379 / 29.760%. Preferring the material prediction without checking variability would also have reduced bag structural Dice to 39.055 / 38.586%.

| Collection | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Juice bottle | 49.148 / 53.012% | 52.317 / 50.088% | 49.579 / 52.671% |
| Breakfast box | 75.304 / 75.668% | 55.134 / 55.210% | 70.761 / 70.848% |
| Screw bag | 92.079 / 91.153% | 50.186 / 49.767% | 91.506 / 90.583% |
| Pushpins | 86.731 / 86.826% | 46.432 / 46.620% | 86.235 / 86.329% |
| Splicing connectors | 32.289 / 37.424% | 12.710 / 8.756% | 31.396 / 35.747% |

## Reproduction

Use the repository environment and the same five roots in this order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$JUICE_BOTTLE" "$BREAKFAST_BOX" "$SCREW_BAG" "$PUSHPINS" "$SPLICING_CONNECTORS")
for seed in 42 7
do
  python -B -m normal_parts.shared_blends_report verify "$seed" "${roots[@]}"
  python -B -m normal_parts.shared_blends_selection verify "$seed" "${roots[@]}"
  python -B -m normal_parts.shared_blends_selection verify-edges "$seed" "${roots[@]}"
done
```

The [first](shared_blends_42.txt) and [second](shared_blends_7.txt) reports compare the previous mask, the new mask alone, their union, and preferring a nonempty new mask. Each row gives the seed, collection, method, region count, logical Dice and overlap count, structural Dice and overlap count, combined Dice, healthy alarms and the two per-photo means. For collections with fewer than two regions, the report carries forward the previous pooled scores and counts under `unchanged` and omits the means. Other previous scores are checked against the earlier archive after refitting.

The [first](shared_blends_interior_42.txt) and [second](shared_blends_interior_7.txt) selection files identify the active row for each collection. Each row also lists the number of interior regions considered and the local, fixed and shift measurements for each. The `verify-edges` control includes regions touching the image border and compares against `shared_blends_selection_*.txt`. The selection step uses healthy images only. The comparison step reads test masks after forming all predictions for a photo. Verification checks numerical reports at the printed precision.
