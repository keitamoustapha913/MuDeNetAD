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
