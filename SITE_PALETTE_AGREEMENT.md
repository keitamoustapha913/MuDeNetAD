# When the neural warning and the local color model point to the same place

A small red mark on bottle 009 was absent from the seed 42 inventory mask. The seed 7 inventory already found it. The [four-product transfer experiment](SITE_POOLED_PATCH.md) gave us two imperfect clues. A network trained on synthetic changes in the other four products found the mark but also flagged familiar color changes on healthy bags. A separate model learned which colors belong with their surroundings, but it often flagged healthy pin trays.

## One review across all five collections

The [review](normal_parts/site_palette_agreement.py) preserves every nonempty inventory mask. It receives a new 320-pixel view from the original photo when the inventory returns nothing. This restriction matters. A prediction with no overlap can still be nonempty and will not be corrected.

1. Fit local ranges on healthy target training photos, reserving the last 48 in filename order. Train the 19-input neural scorer on paired edits from the other four collections, excluding the target. For each edit the network sees original and edited pixels from the same locations. No product label, test photo or coordinate enters the network.
2. On the target, learn groups of similar surrounding colors. Compare the center color with its nearest healthy match in that group and with its nearest match anywhere in the product. Subtract the two log distances as in the relative palette experiment. A large positive value means the color looks particularly unusual here.
3. Require a three by three average of this difference above its maximum on the 48 reserved photos and all healthy validation photos. Require a crossing within an eleven by eleven square centered on the neural maximum. The default experiment also requires the neural maximum to exceed the largest healthy validation peak. The spatial-only control removes that magnitude test.
4. Starting at the confirmed crossings, follow connected pixels above a quarter of the color limit. Use eight neighbors and restore the 640-pixel evaluation size with nearest-neighbor sampling.

The network and the color computation share visual inputs. A joint warning does not imply statistically independent evidence. The window size, thresholds, training perturbations and decision to preserve nonempty masks are engineered. We inspected benchmark errors during development, including the distance between the peaks on bottle 009. This is a retrospective experiment.

## Reproduction

Run from the repository root with the vision environment active. Keep the four sources in the indicated relative order when holding out each product, because order affects the training batches.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
roots=(~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
       .artifacts/five/splicing_connectors .artifacts/five/pushpins)
python -m normal_parts.site_palette_agreement_check "${roots[@]}"
python -m normal_parts.site_palette_agreement_check --spatial-only "${roots[@]}"
python -m normal_parts.site_palette_stability "${roots[@]}"
```

The [replay](normal_parts/site_palette_agreement_check.py) reads the archived inventory counts to select empty predictions and recomputes all affected metrics. It does not update the inventory tables. In each checked line the final array counts additional healthy alarms from the color test, the neural magnitude test, both tests anywhere in the photo, and the selected spatial rule. The [stability probe](normal_parts/site_palette_stability.py) fixes the evaluation population across seeds. It includes all 575 healthy photos plus the 25 distinct photos missed completely by either inventory run. It runs the network only where a color crossing exists, since neither spatial rule can otherwise produce a prediction.

## Comparing the warning rules

We applied the default review to all 585 empty predictions per seed. The two sets differ. At seed 42 there were 567 healthy photos and 18 defective photos in the review. At seed 7 there were 566 and 19. The other test photos already had a prediction.

| Additional healthy alarms | Seed 42 | Seed 7 |
|---|---:|---:|
| Unusual color in this neighborhood | 19 | 18 |
| Transferred neural score over the healthy limit | 11 | 13 |
| Both somewhere in the photo | 0 | 1 |
| Both and close together | 0 | 0 |

At seed 7, both methods flagged healthy tray 112 in different places. The location check rejected it. The color check alone had 17 and 16 additional healthy tray alarms. The neural check alone had eight and ten additional healthy bag alarms.

Only one inventory prediction changed. At seed 42 bottle 009 had 352 predicted pixels, 379 annotated pixels and 276 in common. Its Dice rose from zero to 75.51%. Two fits of the default review reproduced the same changed counts. No logical prediction changed. At seed 7 the inventory had already found that defect, so the review did not affect any mask.

| Seed 42 metric | Inventory | With review |
|---|---:|---:|
| Bottle structural mean Dice | 72.01% | 72.81% |
| Bottle structural pooled Dice | 85.838% | 85.863% |
| Five-product structural mean Dice | 73.59% | 73.77% |
| Five-product combined mean Dice | 79.87% | 79.95% |
| Complete structural misses | 19/432 | 18/432 |
| Healthy alarms | 8/575 | 8/575 |

At seed 7 there were still 20 complete structural misses and nine healthy alarms. This is a small improvement on one photo in a paired replay. It does not show that the extra review improves every product. Its training also requires healthy images of other products. The original inventory results remain the reference.

## Does the trained network consistently locate the mark?

The seed 7 inventory already had a prediction for 009, so the ordinary replay cannot tell us whether the review itself would find it again. We tested the review independently across five neural training starts on the same 600 photos. The neighborhood groups and local thresholds stayed fixed. Only the neural initialization and the sampled synthetic examples changed.

| Training seed | Neural peak above healthy limit on 009 | Location agrees on 009 | Predicted pixels | Overlap |
|---|---|---|---:|---:|
| 42 | Yes | Yes | 352 | 276 |
| 7 | No | Yes | 352 | 276 |
| 13 | No | Yes | 352 | 276 |
| 61 | No | Yes | 352 | 276 |
| 123 | Yes | Yes | 352 | 276 |

The location was more stable than the peak height on this example. The outline counts are for the spatial-only control. The default magnitude check would suppress three of these five warnings. The conditional color model supplies the outline, so equal counts do not imply identical neural outputs.

Only 24 of the 600 photos exceeded the color limit. In every neural run, 009 was the only one with spatial agreement. No healthy photo in the stability probe triggered a joint warning and none of the other 24 previously missed defects was recovered. These repeated checks use the same test photos and do not provide five independent estimates of generalization.

The full spatial-only inventory replay produced the same changed counts, additional healthy alarm counts and aggregate metrics as the default replay at both inventory seeds. The difference on 009 at seed 7 is visible only in the independent probe because the existing seed 7 mask bypasses both review modes.
