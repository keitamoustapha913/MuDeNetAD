# How far should a cut outline extend?

The [radial network](SITE_RADIAL_CUT.md) marked 324 and 264 pixels of the same 1,259-pixel annotation in breakfast box 056. Every marked pixel was correct. It missed the second cut and the edges of the first one. Training images had a darkened region with nearly uniform shadow strength. On the real image the contrast fades near the edge.

## Paired experiments

The [outline comparison](normal_parts/site_cut_extent.py) preserves the original radial alarm and its strongest point. It cannot issue an alarm independently. All methods follow a connected region containing the same point.

1. The original network uses a probability threshold of 0.5.
2. A control lowers this to 0.1. We explored thresholds on the real image before constructing this comparison.
3. A second network trains on the same crops, locations, widths, random draws and masks. The visible change ramps up from the boundary to full strength four strip pixels inside the simulated mark. The outline includes connected pixels above 0.5 from either network.
4. A [linear model](normal_parts/site_cut_choice.py) estimates which of these three outlines will have the highest Dice. It measures the relative areas and probability distributions of the original region and the two possible additions. It learns from threshold-crossing synthetic edits on healthy validation examples at both constant strength and a four-pixel ramp. Ridge regression predicts each candidate's Dice gain over the original in strip coordinates. Ties favor the original.

These comparisons reuse the discovery and calibration procedure. The outline choices and the training simulation are designed by hand. This is a retrospective development experiment.

## Reproduction

Use the environment and roots from the [shared inventory command](SITE_INVENTORY_TOTALS.md#reproduction).

```bash
python -m normal_parts.site_cut_extent_check "${roots[@]}"
python -m normal_parts.site_cut_extent_probe .artifacts/cross/breakfast_box
```

The check starts from the [relief records](SITE_RELIEF.md) and recomputes the original radial masks and alternatives for empty predictions. The probe prints seed, fade distance, edited count, unchanged count, alarms on unchanged examples and mean Dice for the four methods in the order above. Each synthetic condition uses the same random seed 593. Dice is measured on the unwrapped grid and includes zeros for missed edits. The real-photo comparison uses pixels in the original image coordinates.

## Real-photo results

In the five-product replay, the only changed photo relative to the original radial results was damaged breakfast box 056. The other four products had no eligible moving surfaces. The annotation covers 1,259 pixels.

| Seed | Method | Predicted | Overlap | Dice |
|---|---|---:|---:|---:|
| 42 | Original | 324 | 324 | 40.93% |
| 42 | Lower threshold, selected | 434 | 429 | 50.68% |
| 42 | Faded training | 436 | 429 | 50.62% |
| 7 | Original | 264 | 264 | 34.67% |
| 7 | Lower threshold | 390 | 388 | 47.06% |
| 7 | Faded training, selected | 367 | 365 | 44.90% |

The selected outline covered 105 and 101 additional annotated pixels at the cost of five and two false positives. Most of the damage remains outside the predicted outline, including the second angled cut. The lower threshold alone matched or exceeded the selected outline on this photo. There is no evidence here of a real-photo advantage from the additional network over that control.

## Synthetic transfer

Each row measures 226 edits on healthy test strips. None of the 80 unchanged controls raised an alarm in any condition. A ramp of zero denotes the original edit. A larger ramp makes edges fainter.

| Seed | Ramp | Original | Lower threshold | Faded training | Selected |
|---|---:|---:|---:|---:|---:|
| 42 | 0 | 34.52% | 29.74% | 30.36% | 34.05% |
| 42 | 2 | 35.14% | 31.11% | 31.80% | 34.92% |
| 42 | 6 | 20.52% | 23.13% | 23.65% | 21.51% |
| 7 | 0 | 28.52% | 25.90% | 27.13% | 27.78% |
| 7 | 2 | 25.95% | 25.31% | 26.23% | 26.28% |
| 7 | 6 | 13.55% | 16.73% | 16.38% | 16.22% |

The selector reduced the loss on sharp marks from expanding every prediction. Both runs still lost some accuracy on the original synthetic edits. Both improved on the faintest edits. This trade-off and the single real case warrant keeping selection optional.

For integrated fitting add `--chroma-field learned --relief --cut-extent` to the inventory command. The existing `--radial-cut` option keeps its previous behavior. To audit the [selected counts](site_cut_extent_counts.csv), run `python -m normal_parts.site_inventory_audit --cut-extent "${roots[@]}"`.

The five-product count audit passed all 15 pooled targets at both seeds, including every single-photo omission. Mean structural Dice reached 74.03% and 73.69%. Mean combined Dice reached 80.06% and 79.76%. The selected replay retains 16 complete structural misses in each run, no complete logical misses, and 8 and 9 healthy alarms.

## Fresh integrated verification

At seed 42, training the full breakfast box pipeline with `--chroma-field learned --relief --cut-extent` reproduced every one of the 275 archived records by identifier, predicted area, annotated area and intersection. This includes the larger outline on 056. There were nine complete structural misses and one healthy alarm. Matching counts do not prove pixel-for-pixel identity.

The fresh seed 7 fit also matched all 275 records, including 056. It missed ten of 90 damaged boxes and raised no healthy alarms. Across both fits, all 550 identifiers and their three pixel counts matched the archived replay.
