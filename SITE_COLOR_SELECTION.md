# Choosing a brightness signal from healthy examples

A [shared predictor](SITE_COLOR_TRANSFER.md) suppressed an alarm on a healthy reflection and recovered four real marks, yet found only 16 or 15 of 94 artificial edits on the upper label. That frame frequently reaches maximum brightness. The lower frame never reached it in our healthy training sample. We investigated whether the system could choose how to describe brightness from examples of each view.

## A decision made before inspecting test photos

We train two small networks on the same 277,248 healthy samples from three other collections. Both predict the difference between central and surrounding color spread. One receives a clipping indicator. The other receives the amount by which central brightness exceeds surrounding brightness, floored at zero. This preserves the size of positive changes while withholding the size of negative changes.

Each tracked view gets its usual calibration on healthy training and validation observations. We then take the unmodified validation views and make copies with a disk of color removed, preserving the maximum channel. A fixed random generator selects interior positions. The radius is one third of the maximum interior distance, rounded to at least one pixel. We count an edit as detected when the local and neural alarms agree somewhere inside that disk. The candidate with more hits supplies the predictor for the entire view. Ties keep the clipping indicator.

| Validation view | Clipping hits, 42 / 7 | Positive contrast hits, 42 / 7 | Selected |
|---|---:|---:|---|
| Upper frame | 9 / 8 | 30 / 36 | Positive contrast |
| Lower frame | 53 / 53 | 29 / 36 | Clipping |
| Traced strip | 40 / 33 | 53 / 53 | Positive contrast |

The code uses the same experiment for each eligible view. It takes no product names or supplied coordinates. This is automatic selection between two engineered inputs to frozen networks. The trackers, outlines, edit type and selection criterion are still engineered. We reused validation images for calibration and synthetic selection. The benchmark informed this investigation, including which alternatives to compare.

## Real-photo replay

In both starts, positive contrast alone recovered connector 001, connector 004 and bottle 070 but missed bottle 072. The selected combination recovered all four with no new healthy alarms. All per-photo counts match the earlier shared residual predictor, including the [recorded digests](SITE_COLOR_TRANSFER.md#reproduction). All 15 pooled goals still pass. This comparison refits the new stage on cached healthy observations, evaluates 224 eligible empty masks per seed and retains earlier counts elsewhere. A full fresh run through selection remains outstanding.

## Controlled tests after selection

These edits start from good test photographs and rerun tracking. The frame disks use the earlier area-based radius and seed 39. The strip edits follow the connection and move the channels partway toward their mean. Validation used disk edits in the tracked views. Each row gives seeds 42 / 7. Mean Dice includes misses.

| Challenge | Previous hits | Selected hits | Previous mean Dice | Selected mean Dice |
|---|---:|---:|---:|---:|
| Upper frame, 94 | 16 / 15 | 71 / 80 | 16.53 / 15.46% | 74.78 / 84.13% |
| Lower frame, 93 | 88 / 88 | 88 / 88 | 89.35 / 89.35% | 89.35 / 89.35% |
| Wire halfway, 119 | 113 / 108 | 109 / 113 | 84.13 / 80.45% | 81.85 / 84.38% |
| Wire three quarters, 119 | 108 / 108 | 110 / 110 | 79.96 / 79.96% | 81.06 / 81.06% |
| All 425 edits | 325 / 319 | 378 / 391 | 69.15 / 67.89% | 81.71 / 84.49% |

Most of the gain comes from the upper frame. The first seed lost four halfway wire detections. The 425 edits include repeated photographs at different settings. This experiment measures sensitivity to color loss and cannot establish improvement on real defects or unrelated products.

## Reproduction

The first command prints validation counts and controlled tests. The second includes the positive-only and selected variants as `transfer_positive` and `transfer_selected`.

```bash
python -m normal_parts.site_color_transfer_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS"
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --color-transfer
python -m unittest tests.test_site_color_selection tests.test_site_color_transfer tests.test_site_cross_section tests.test_site_pallor tests.test_site_correspond_flags
```
