# Finding a torn label or missing character

The [color detector](SHARED_DISCOLORATION.md) intentionally excludes printed labels while inspecting the material around them. Neither run marked a single pixel in structural photos 058–084. A missing character can cover fewer than 100 pixels. On the earlier quarter-size grid, that leaves only a handful of cells.

## Comparing the same part across healthy examples

We reuse the regions found by the placement network and return to the 320 by 640 working images. The smaller region identified by the variant study tells us which label needs separate templates for each appearance group. The other label shares one template across all groups. No label coordinates or printed words are supplied.

For each component, start with the actual healthy crop closest to the median. Match its interior to each healthy example using normalized correlation. Refine the position and tilt with enhanced correlation coefficient alignment, falling back to translation when the fit fails or moves too far. Update the median template three times. Starting with an unaligned average blurred the characters and sometimes shifted the template onto the edge of the label.

We learn typical color at two scales and local brightness detail at every aligned pixel. Differences are divided by healthy variation plus a noise allowance. We fit separate reference statistics for translation alone and for translation with small rotations. This stage uses statistical comparisons and conventional registration on top of neural region discovery.

## Deciding when to warn

- Require a peak in the interior above 1.25 times the strongest healthy training or validation peak. Follow connected differences to a lower cutoff, including pixels near the edge. Reject tiny fragments and masks covering over 30% of the crop.
- Skip poorly matched components and images where an earlier warning already covers more than half the largest component area. This can miss simultaneous defects.
- Map both predictions back into the original image. Require at least one newly highlighted pixel in common, then add the refined prediction to the earlier warning. The two masks are compared at image level, so agreement on one defect can admit another region.

The matching windows, score cutoffs and agreement rule are engineered. Test failures influenced the design, including the decision to check agreement after seeing a false alarm. The fits use healthy photos only. These results remain retrospective.

## What changed on small defects?

On structural photos 058–084, both alignment methods overlapped all 27 annotations. The prior prediction was empty on every one. Pooled Dice over these photos reached 71.07% with translation alone and 74.60% with the tilt correction. Across the same 27 photos the corrected outlines averaged 74.65% Dice when each photo counted equally. Each of these subset scores excludes healthy photos. The full benchmark below includes false alarms.

This improvement comes from inspecting the learned regions in their local coordinates at higher resolution. The comparison measures how much the extra tilt correction helps. It does not separate the effects of resolution, region discovery and the local statistics.

## Full bottle results

Each pair shows seeds 42 and 7. Both runs tested the same 94 damaged and 94 healthy photos, plus 142 logical anomalies.

| Method | Structural Dice | Mean structural Dice per damaged photo | Damage overlap | Healthy alarms |
|---|---:|---:|---:|---:|
| Previous | 74.862 / 75.861% | 32.224 / 31.507% | 42 / 41 | 6 / 6 |
| Translation | 76.761 / 77.820% | 61.474 / 61.630% | 79 / 79 | 6 / 6 |
| Translation and tilt | 76.777 / 77.833% | 62.267 / 62.396% | 79 / 79 | 7 / 7 |
| Require agreement | 76.838 / 77.897% | 62.267 / 62.396% | 79 / 79 | 6 / 6 |

The final detector reached 85.407 / 84.847% logical Dice and 84.296 / 84.034% combined Dice. Fifteen damaged bottles still had no overlap in each run, and the structural target remains unmet. The relatively small pooled gain hides a large improvement when every damaged image has equal weight.

## Reproduction

The report refits the previous bottle inspector and checks its pooled metrics and counts. All four other collections decline the check and reuse archived results. Run from the repository root in the project Python environment.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_imprint_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_imprint_final_42.txt) · [Seed 7 report](shared_imprint_final_7.txt)
