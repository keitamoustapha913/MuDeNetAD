# Can the inspector tell an empty position from a broken part?

The [occupancy experiment](SHARED_SITE_LIMITS.md) found more damaged trays by tightening healthy limits, but the outlines got worse. Marking a whole position can explain a missing object. A small break needs a much smaller outline.

## Experiment

We used the same healthy qualification across five products. Only pushpins had a recurring count of at least two colored groups in every sampled training and validation photo. The [position network](SHARED_MOBILE_SITES.md) learned 15 regions. Each of the 96 training photos supplied 15 foreground masks, resized to 32 by 32 within their own regions. There were no product names, preset coordinates or real defect labels in training.

A [convolutional network](normal_parts/shared_site_edits.py) sees a healthy mask, a blank, two superimposed masks or one with a random slice removed. One output classifies the change. Another predicts affected pixels. Each class must beat the healthy class and exceed its largest margin over that class on the 69 healthy validation photos. A vacancy marks the learned region. A surplus marks its colored material. Only partial damage uses the predicted outline.

We tested three training methods, each with 700 batches of 48 examples.

* **Hard** uses sharp cuts and trains the outline predictor on all four classes using weighted binary cross-entropy.
* **Soft** smooths the cut over one pixel. This checks whether unrealistically sharp boundaries explain the errors.
* **Dedicated** keeps sharp cuts and trains the outline predictor only on partial damage with weighted cross-entropy and a Dice loss. Both the selected examples and the loss change together. The classifier still learns all four classes.

## Measuring the gap between recognizing and drawing a cut

For each seed we drew 1,024 random edits of healthy validation crops and evaluated only the partial cuts. The same source crops also set the healthy alarm limits. This is a diagnostic on new edits of calibration photos. It cannot establish performance on independent defects. The table uses sharp cuts and counts a rejected cut as an empty prediction.

| Training | Cuts recognized of 238, seed 42 | Dice | Cuts recognized of 244, seed 7 | Dice |
|---|---:|---:|---:|---:|
| Hard | 130 | 0.000% | 138 | 0.000% |
| Soft | 125 | 0.030% | 122 | 0.087% |
| Dedicated | 135 | 13.546% | 119 | 12.084% |

The classifier could flag many cuts even when the predicted pixels missed them entirely. Changing edge sharpness did little. Giving the outline predictor a dedicated task improved localization even in the second run, where the classifier recognized fewer cuts.

## Real test photos

Pairs are seeds 42 and 7. A hit requires at least one correct pixel. Healthy false positives count against pooled Dice.

| Method | Logical Dice | Structural Dice | Structural hits of 81 | Healthy alarms of 138 |
|---|---:|---:|---:|---:|
| Earlier occupancy rule | 85.413 / 85.291% | 19.448 / 23.083% | 12 / 11 | 0 / 0 |
| Hard, partial only | 0 / 0% | 0 / 0% | 0 / 0 | 9 / 7 |
| Dedicated, partial only | 0 / 0% | 1.434 / 1.060% | 2 / 4 | 9 / 4 |
| Hard, all predictions | 84.347 / 84.301% | 10.203 / 10.155% | 12 / 8 | 9 / 7 |
| Dedicated, all predictions | 85.117 / 84.971% | 23.273 / 26.396% | 15 / 14 | 13 / 4 |

The dedicated model improved both pooled scores over the original joint model in both runs. Its false alarms make it a poor replacement for the shared inspector. The binary foreground masks lose texture and can discard thin, weakly colored extensions. A useful next test would compare the same edits with and without the original image detail. These retrospective results cover only one eligible category and leave the [shared inspector](FIVE_PRODUCT_PROGRESS.md#shared-inspector-results) unchanged.

## Reproduction

Each of the three [reports](shared_site_edits_results.txt) matched a second run byte for byte.

```sh
for edge in hard soft dedicated; do
  echo "$edge"
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m normal_parts.shared_site_edits_report "$edge" \
    /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
done
```

Qualification rows list modal count, training and validation matches and eligibility. Synthetic rows give edge smoothing (0 or 1), total cuts, recognized cuts and pooled Dice. Real rows give method, logical Dice and hits, structural Dice and hits, combined Dice, healthy alarms and mean per-photo logical and structural Dice in percent. Whole uses vacancies and surpluses. Joint adds partial predictions. Fallback uses partial predictions only when the earlier occupancy rule stays silent.
