# What if only one end loses its familiar appearance?

On two damaged connectors the detector reported incompatible component types and highlighted a healthy wire. On nine more it missed the damage completely. The colored area on one end had become faint or fragmented. The other end still provided an estimate of the expected component size.

## Predicting the affected area

The shared inventory experiment checks both sides of the axis discovered from healthy images. When both sides have evidence, the narrower response is the candidate. We take the nearest learned height to the opposite support's height, add the typical link width and use the learned support depth. Within one learned spacing of the estimated center we find the brightest region of that size.

We measure how colorful the strongest tenth of pixels are using the 90th percentile of each pixel's largest minus smallest color channel. Across 360 training and 60 validation photos the lowest healthy value was 216 in both runs. We only replace the prior prediction below three quarters of that healthy minimum. Without evidence on both sides we leave the decision alone.

The learned variant uses the same trigger. It trains a small neural network to distinguish provisional healthy support pixels from surrounding pixels using brightness, local mean and local variation. It moves the predicted rectangle to maximize average network confidence. The direct comparison keeps the brightness estimate. Both methods still use a rectangular footprint, a manually chosen percentile and a manually chosen margin.

## Results on all 312 connector photos

| Seed | Method | Structural Dice | Mean structural Dice per damaged photo | Structural misses | Combined Dice |
|---|---|---:|---:|---:|---:|
| 42 | [Link texture](SITE_SPAN_TEXTURE.md) | 20.824% | 12.394% | 68/85 | 91.438% |
| 42 | Direct | 72.752% | 23.974% | 59/85 | 93.088% |
| 42 | Learned | 72.515% | 23.917% | 59/85 | 93.077% |
| 7 | Link texture | 22.405% | 12.613% | 68/85 | 91.421% |
| 7 | Direct | 72.831% | 24.070% | 59/85 | 93.063% |
| 7 | Learned | 72.626% | 24.020% | 59/85 | 93.054% |

The paired replay changed eleven structural masks in each run. Nine gained their first overlap. All logical and healthy masks stayed fixed. Logical Dice was 94.022% and 93.994%, with 11 misses in 108 logical cases and no alarms in 119 healthy cases. The direct implementation reproduced the prototype pixel for pixel on both runs. A fresh end-to-end run reproduced the learned scores at both seeds. The neural localization step did not outperform the brightness comparison.

Large defects explain the jump in pooled Dice. Most damaged photos still have no overlap. We inspected test failures during development, so these numbers measure retrospective progress and need independent validation.

Append `--partner direct` or `--partner learned` to the [link texture command](SITE_SPAN_TEXTURE.md#reproduction). Run `python -m unittest tests.test_site_partner tests.test_site_span_texture tests.test_site_border_link tests.test_bridge tests.test_site_inventory_outline` for focused checks.
