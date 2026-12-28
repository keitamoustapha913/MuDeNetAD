# Learning smaller repeated parts inside a support

A connector can keep its normal size and wire position when just one small lever is damaged. The [partner check](SITE_PARTNER.md) often saw an ordinary connector in these photos. We investigated whether the repeated positions that healthy wires occupy could give us automatic examples of individual parts.

## Training and prediction

The learned correspondences give the number of positions on each end. The measured spacing, typical width and support height give a crop around each position. We reflect one side so the two ends face the same way. On this dataset, 360 healthy photos produced 2,400 training crops. Another 60 healthy photos supplied 400 calibration crops.

A small autoencoder compresses a 12 by 6 color image into eight numbers and reconstructs it. During training we randomly hide portions of each crop. At inference we measure reconstruction error on visible crops. A slanted end can shift a crop sideways, so we try three horizontal offsets. Even the best match must exceed the maximum unshifted healthy error before we warn. We return only the highest scoring cell when the incoming prediction is empty.

A separate check handles an extra support lying between the other two. It tests size and separation against learned dimensions and chooses the brighter of two candidate footprints. The direct comparison keeps this same check and flags low average color contrast below 90% of the healthy minimum. These decisions, the crop layout and the search offsets remain engineered.

## Paired comparisons on 312 photos

| Seed | Method | Structural Dice | Mean structural Dice per damaged photo | No overlap | Combined Dice |
|---|---|---:|---:|---:|---:|
| 42 | Incoming | 72.752% | 23.974% | 59/85 | 93.088% |
| 42 | Extra support only | 76.825% | 26.156% | 57/85 | 93.238% |
| 42 | Extra and direct | 82.309% | 38.857% | 44/85 | 93.455% |
| 42 | Extra and learned | 82.835% | 39.322% | 43/85 | 93.478% |
| 7 | Incoming | 72.831% | 24.070% | 59/85 | 93.063% |
| 7 | Extra support only | 76.899% | 26.251% | 57/85 | 93.213% |
| 7 | Extra and direct | 82.077% | 38.576% | 44/85 | 93.416% |
| 7 | Extra and learned | 82.077% | 38.576% | 44/85 | 93.416% |

A fresh end-to-end refit reproduced the learned scores at both seeds. Both variants reproduced their prototype masks pixel for pixel in paired replays. The neural method gained one extra overlap on photo 023 at seed 42. Its rectangle captured only a fraction of that defect. There is no consistent neural advantage across seeds. Logical Dice remained 94.022% and 93.994%, with 11 misses in 108 cases. Neither run flagged any of the 119 healthy photos.

The 85% structural target is still unmet. About half the damaged photos have no correct pixels. Test failures informed the design, so independent evaluation remains essential.

## Reproduction

```sh
python -m normal_parts.site_inventory_check /path/to/splicing_connectors \
  --partial --local --unseen --fragment --interior --bare-ends --arc-search \
  --radial-scale direct --outline stat --edges --faint-opening learned \
  --span-texture --partner direct --link-cells learned
python -m unittest tests.test_site_link_cells tests.test_site_partner tests.test_site_span_texture tests.test_site_border_link tests.test_bridge tests.test_site_inventory_outline
```

Replace the last option with `--link-cells direct` for the color comparison. Omit it for the incoming model.
