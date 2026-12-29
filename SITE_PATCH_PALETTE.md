# Can one outline network recover missed damage across products?

After the [material spread experiment](SITE_MATERIAL_SPREAD.md), 94 and 86 of 432 damaged photos still had zero overlap. Some unusual patches on metallic parts contained colors that also appeared individually on healthy products. Averaging color before testing it lets us ask whether a whole neighborhood looks familiar.

## Same procedure on all five collections

For each product, use every third healthy training photo to build two palettes. Average the color over 7 and 17 pixel squares and sample every third pixel. Each palette stores observed combinations of the green channel, red minus blue, and green minus the average of red and blue. The latter two receive finer quantization. Measure distance to the nearest occupied bin in this three-dimensional space.

Smooth the resulting distances over five by five sample positions. Both scales must exceed their respective limits at the same location. Each limit is 1.3 times the largest healthy validation score or 1.75 bin units, whichever is larger. Only empty predictions are reviewed. The peak maximizes the weaker of the two normalized scores.

We also tried raw color and texture histograms, a classifier trained on disrupted channel combinations, and a 33-pixel average. These produced false alarms on healthy products, including pushpin trays. The windows, quantization and alarm limits reflect benchmark feedback. The experiment is retrospective.

## What the neural network learns

For each product and seed, simulate 240 elliptical color changes with varying blur, size and strength on healthy crops. Keep examples that trigger the two-scale alarm. Sample 256 positions per retained example. The network predicts which positions belong to the simulated defect using five local distance measurements, each log transformed and normalized by its peak.

One network per seed learns from the pooled examples. A transfer comparison omits the target collection from outline training but still learns its palettes and limits from its own healthy photos. A negative control rolls the training labels by one example within each batch. Each outline keeps only the connected component containing the peak.

## Five-product comparison

Pairs show seeds 42 and 7. Mean structural Dice gives each damaged photo equal weight.

| Method | Pooled structural Dice (%) | Mean structural Dice (%) | Misses of 432 |
|---|---:|---:|---:|
| Previous | 79.041 / 75.790 | 55.683 / 56.665 | 94 / 86 |
| Fine scale alone, direct outline | 79.132 / 75.863 | 56.725 / 57.386 | 86 / 80 |
| Two scales, direct outline | 79.131 / 75.863 | 56.722 / 57.383 | 86 / 80 |
| Scrambled labels | 79.041 / 75.790 | 55.683 / 56.665 | 94 / 86 |
| Other four products, probability above 0.5 | 79.135 / 75.863 | 56.784 / 57.409 | 86 / 80 |
| All five products, probability above 0.5 | 79.141 / 75.866 | 56.832 / 57.415 | 86 / 80 |
| All five products, probability above 0.1 | 79.145 / 75.879 | 56.971 / 57.588 | 86 / 80 |

The direct outline uses 20% of the smoothed fine-scale distance at the selected peak. The fine-scale control found the same cases as the two-scale alarm. The neural network improved average coverage. We selected 0.1 after comparing results. This wider outline reduced Dice on screw bag 050 by 13.5 and 11.2 points compared with 0.5. It improved connector 013 by 27.7 and 24.6 points.

| Product | New overlaps | Structural Dice (%) | Remaining structural misses |
|---|---:|---:|---:|
| Screw bags | 5 / 3 | 52.445 / 52.193 | 32 / 29 |
| Splicing connectors | 3 / 3 | 85.443 / 85.660 | 10 / 10 |

Two bags recovered in the first run already had nonempty predictions in the second. One of those predictions missed the damage entirely. This review cannot correct a misplaced warning. The three other products retained all previous counts.

Across all five products logical Dice stayed at 87.050% and 87.684%. Combined Dice reached 86.233% and 86.775%. Healthy alarms stayed at 15 and 21 of 575. The shared outline model is one learned part of a hybrid system. The thresholds and synthetic edits remain hand-designed.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_route "${roots[@]}" --patch-palette
python -m unittest discover -s tests -p test_site_patch_palette.py
```

The verification reused incoming counts, rebuilt palettes and calibration from original photos, and refit the networks. All two-scale comparisons matched the exploratory counts on eligible photos. Every method passed image class, annotation area and overlap bounds checks across all 1,568 photos per seed.
