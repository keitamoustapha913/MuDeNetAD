# Does one attachment predict the other?

Several connector photos received no warning even though the wire joined different positions on two otherwise compatible ends. The [size and color check](SITE_SPAN_VOTES.md) cannot distinguish that situation. Measuring absolute height would also confuse a shifted connector with an incorrectly attached wire.

The [optional attachment experiment](normal_parts/site_attachment_offsets.py) reuses the axis and gap discovered from healthy images. On each side it estimates the center of the colored support and finds the strongest color contrast in five nearby columns. The median peak height minus the support center gives the relative attachment height. A small network learns to predict the second offset from the first using healthy training photos. It must halve the mean absolute error of a constant prediction on healthy validation images. Only connectors produced warnings.

A prediction error outside the healthy range triggers a warning if both sizes and their difference remain within the healthy ranges. The stricter version also requires peak contrast at least as strong as the weakest healthy attachment. The highlighted area spans the gap between the ends and the range of the two attachment heights, extended by the median support width. This outline and the measurement procedure are hand designed. No product names or supplied coordinates enter the model.

## Healthy prediction control

We fit on 360 healthy connectors and measured mean absolute prediction error on 60 healthy validation images. Units are pixels on the 128 by 128 grid. For the shuffle control, we permuted only the first column of training offsets using NumPy default_rng with the run seed, then trained the same network. Validation pairs stayed intact.

| Predictor | Seed 42 | Seed 7 |
|---|---:|---:|
| Training median | 8.995 | 8.995 |
| Network trained on shuffled pairs | 8.649 | 8.532 |
| Copy the first offset | 2.056 | 2.056 |
| Network trained on intact pairs | 1.895 | 1.905 |

This supports a predictable relationship on healthy examples. It does not show that the learned prediction produces better defect outlines.

## Results

The following policies fill empty predictions after the [texture experiment](SITE_TEXTURE_REGIONS.md). Entries show percentage Dice for seeds 42 and 7.

| Connector policy | Logical | Structural | Combined |
|---|---:|---:|---:|
| Previous | 57.885 / 56.361 | 19.450 / 21.578 | 56.010 / 53.652 |
| Direct difference | 64.678 / 63.563 | 18.214 / 19.888 | 61.861 / 59.823 |
| Neural prediction | 64.678 / 63.801 | 18.214 / 19.888 | 61.861 / 60.044 |
| Neural with contrast check | 64.678 / 63.801 | 18.774 / 20.646 | 62.131 / 60.323 |

The direct comparison performed similarly. The relationship accounts for most of the gain. This experiment provides little evidence of a benefit specific to the neural network.

The contrast check increased correct logical overlap from 64 / 65 to 88 / 89 of 108 connectors. Mean logical Dice per connector rose from 29.827 / 30.618% to 47.583 / 48.164%. One additional damaged connector had some overlap per run, but the broad outline included many healthy pixels and lowered structural Dice. The other four products were unchanged. Development used benchmark feedback.

## Reproduction

The fourth report column is the contrast check on empty predictions. The remaining three columns give the new warning priority over existing predictions.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -u -m normal_parts.site_inventory_route --attachments .artifacts/cross/breakfast_box ~/Downloads/juice_bottle .artifacts/cross/screw_bag .artifacts/five/{splicing_connectors,pushpins}
```

The full five-product mixture run reproduced the earlier totals. We verified the later stages separately. For the attachment check we reloaded the photos, recomputed layouts, retrained the predictors and combined their outputs with the earlier texture counts. Predicted, annotated and overlapping pixel counts matched the first evaluation for every policy and photo at both seeds. A separate healthy-only run reproduced the prediction control.
