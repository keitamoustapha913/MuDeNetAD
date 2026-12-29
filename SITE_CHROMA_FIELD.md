# When a familiar color appears in an unusual place

The [color and location review](SITE_PALETTE_AGREEMENT.md) missed breakfast box 038. All the color combinations inside its annotation also occurred somewhere on healthy products of that category. The pieces in question covered an unusually large patch of bright material for that location. In the 33-pixel window the largest green minus blue change there was 9.33 local standard deviations after a small numerical offset. The strongest healthy response inside the corresponding discovered compartment was 6.54. We used the benchmark to identify this difference and explore window sizes.

## Finding reliable areas without compartment coordinates

The [spatial color check](normal_parts/site_chroma_field.py) fits each product independently. Every fit uses the same algorithm. It receives healthy photos with the long side resized to 640 pixels. It has no category input, material labels, specified compartment layout or access to the other four products.

1. Subtract the three color channels in pairs. A common brightness shift cancels out. Average each difference over windows 9, 17 and 33 pixels wide and sample every fourth pixel. Estimate a mean and standard deviation at each position from normal training photos.
2. Identify locations with a strong, consistent color difference. Divide the absolute mean by the standard deviation plus three intensity levels. Take the largest ratio across channel pairs at each scale and average across scales. Otsu's method separates stronger from weaker areas. Erode the result with a seven by seven window and discard components smaller than 49 grid cells.
3. For each new photo measure absolute deviations from those means divided by the standard deviation plus one. Average over scales for each color pair, take the largest pair response and smooth over seven by seven cells. Require a peak in the stable area above every healthy training and validation peak. Only empty inventory predictions are eligible.
4. The direct outline follows the connected area above the midpoint between the peak and the median stable response. The learned outline follows the connected positive neural predictions containing the peak. Both use the same statistical warning.

A full-image prototype found stronger deviations along the tray and outside the product. Separate limits per discovered material also flagged healthy box 007. The shared stable area and one alarm level per collection eliminated those particular errors. The choice of filters, stability measure and outline rules remains engineered.

## Learning the outline

For each fit the network sees 512 crops from healthy training photos. About four out of five crops receive a blurred elliptical patch with a random change to each color channel. The network receives the strongest normalized channel difference at each of the three scales. It learns the mask of the edit, including unmodified examples with an empty target. No real defect annotation supplies a training target.

## Paired replay against the inventory

We held the [inventory results](SITE_INVENTORY_TOTALS.md) fixed and reviewed empty predictions. The same code found eligible areas on bottles, breakfast boxes, bags and connectors. It abstained on pushpins because no area survived the stability filter. Both the direct and learned outline variants changed only the rows below. No new healthy alarm was added.

| Breakfast box | Seed | Annotated pixels | Direct Dice | Learned pixels | Correct pixels | Learned Dice |
|---|---:|---:|---:|---:|---:|---:|
| 038 | 42 | 3,337 | 74.60% | 2,512 | 2,444 | 83.57% |
| 038 | 7 | 3,337 | 74.60% | 2,304 | 2,282 | 80.91% |
| 012 | 7 | 1,608 | 77.71% | 1,264 | 1,125 | 78.34% |

The seed 42 inventory already marked 012. Two fits using the same seeds reproduced the learned pixel counts above. The [archived breakfast box rows](site_chroma_field_counts.csv) retain every earlier nonempty prediction.

| Metric | Inventory 42 / 7 | With learned outline 42 / 7 |
|---|---:|---:|
| Box structural misses | 12 / 14 | 11 / 12 |
| Box mean structural Dice | 63.65% / 61.34% | 64.58% / 63.11% |
| Box pooled structural Dice | 89.566% / 88.684% | 89.661% / 88.815% |
| Five-product structural misses | 19 / 20 | 18 / 18 |
| Five-product mean structural Dice | 73.59% / 73.08% | 73.78% / 73.44% |
| Five-product mean combined Dice | 79.87% / 79.49% | 79.96% / 79.65% |

All 15 pooled targets passed at both seeds and after every single-photo omission. These figures exclude the separate bottle review. The inventory baseline remains unchanged. The gains involve two distinct defective photos on a development benchmark. Generalization and reliable detection on moving objects remain open questions.

## Reproduction

Use the vision environment and run from the project root.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
roots=(~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
       .artifacts/five/splicing_connectors .artifacts/five/pushpins)
python -m normal_parts.site_chroma_field_check "${roots[@]}"
python -m normal_parts.site_inventory_audit --chroma-field "${roots[@]}"
python -m normal_parts.site_chroma_field_probe "${roots[@]}"
```

For a fresh fit add `--chroma-field learned` to the [inventory command](SITE_INVENTORY_TOTALS.md#reproduction). Use `direct` for the non-neural outline. The separate audit flag selects the archived learned-outline replay and checks the photo sets and annotated areas against the original masks.

## Can the network make the alarm decision?

The `--chroma-field neural` option no longer uses the smoothed deviation peak to accept a mask. Within the learned stable area, group adjacent positive network outputs and sum their raw values per connected component. Keep the highest scoring component only if it exceeds every healthy training and validation component score. The spatial statistics, positive score cutoff and grouping rule remain engineered.

In preliminary box checks, the strongest single neural pixel missed 038 at seed 42. A connected area count alone missed it at both seeds. Summing the positive scores gave 274.43 and 280.31 on that photo against healthy limits of 201.54 and 133.54. We chose the sum after these comparisons. In a separate five-product replay, this network score and outline reproduced all three changed pixel counts from the learned-outline experiment. Neither variant produced any additional healthy alarms. This does not imply the complete detector is neural.

## Can the warning distinguish a moved patch from an edit boundary?

The [patch-copy check](normal_parts/site_chroma_field_probe.py) uses healthy test photos. It picks a destination in the stable area, then pastes a square up to 48 pixels wide from a second healthy photo. Both versions use the same donor and destination. One copies the corresponding position and the other takes a random source position. The experiment restarts its random generator at seed 123 for each collection. It runs the color check by itself, bypassing earlier inventory predictions.

Across all 437 same-location copies, none of the five methods raised an alarm. The table shows how many random-location copies the prediction overlapped. Mean Dice includes zeros.

| Product | Copies | Direct overlap / mean Dice | Learned outline overlap / mean Dice, 42 and 7 | Neural alarm overlap / mean Dice, 42 and 7 |
|---|---:|---:|---:|---:|
| Bottle | 94 | 58 / 41.28% | 58 / 51.84%, 58 / 50.45% | 29 / 25.21%, 31 / 26.50% |
| Box | 102 | 68 / 46.40% | 67 / 50.46%, 67 / 48.65% | 39 / 30.55%, 58 / 40.20% |
| Bag | 122 | 1 / 0.69% | 1 / 0.69%, 1 / 0.65% | 0 / 0%, 0 / 0% |
| Connector | 119 | 21 / 11.13% | 21 / 10.02%, 21 / 10.83% | 12 / 5.98%, 9 / 5.00% |

Pushpins had no eligible area. The fully scored neural variant was less sensitive to these transfers than the statistical warning with learned boundaries. The test only measures whether a copied patch is found. Random moves can preserve the material, especially in a freely moving inventory, so a missed copy need not represent a missed industrial defect.

## Combining the two reviews

We applied the [independent neighborhood confirmation](SITE_PALETTE_AGREEMENT.md) after the learned outline replay with `python -m normal_parts.site_palette_agreement_check --chroma-field --spatial-only "${roots[@]}"`. Only bottle 009 at seed 42 changed in that step.

| Five products | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 91.375% | 91.266% |
| Pooled structural Dice | 88.436% | 87.944% |
| Pooled combined Dice | 91.096% | 90.949% |
| Mean structural Dice | 73.96% | 73.44% |
| Mean combined Dice | 80.033% | 79.652% |
| Complete structural misses out of 432 | 17 | 18 |
| Additional healthy alarms | 0 | 0 |

One seed narrowly exceeded 80% mean combined Dice. The other remained below it. The result is a paired replay using the same development benchmark and does not establish a reliable pass of the stricter target.

The [scale comparison](SITE_CHROMA_RANK.md) tests whether the network can learn which neighborhood size matters for a misplaced patch.

## Fresh training verification

Fresh breakfast box fits at seeds 42 and 7 with `--chroma-field learned` reproduced all 550 archived records, 275 per seed, including photo identifiers and predicted, annotated and overlapping pixel counts. There were 11 and 12 complete structural misses and one and zero healthy alarms, respectively. This check compares counts. Different masks can have the same counts.
