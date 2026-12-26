# Where should a warning stop?

A [diagnostic calculation](RIM_SCAN.md) shows that the shared inspector cannot reach 85% structural Dice on screw bags by recovering complete misses alone. We tested whether nearby color boundaries help correct partial predictions.

We started with the existing mobile warnings, before the blocked-opening fallback. For each reasonably compact warning, GrabCut fits local color distributions to the proposed region and its surroundings. We keep the original warning. If any pixel of a connected addition reaches the outside margin of the search band, we reject that whole addition. An edge that continues to the limit of our search could be a neighboring object. The three search widths, one-pixel tolerance, crop and size rules are manually selected.

## Paired mask comparison

We verified both cached inspectors against the saved pixel counts on 341 photos each. Both comparisons keep the blocked-opening fallback unchanged on photos with no prior warning. We independently regenerated the color expansions during the second experiment and checked their counts against the first.

| Policy | Structural Dice at 42 | Structural Dice at 7 |
|---|---:|---:|
| Original | 72.50% | 75.69% |
| Replace the outline within seven pixels | 70.42% | 74.71% |
| Allow any growth within seven pixels | 73.28% | 75.49% |
| Reject additions reaching the margin, three pixels | 72.58% | 75.75% |
| Reject additions reaching the margin, seven pixels | 72.96% | 76.12% |
| Reject additions reaching the margin, fourteen pixels | 73.04% | 75.34% |
| Require agreement between seven and fourteen pixels | 72.96% | 76.12% |

We selected the seven-pixel rule for complete retraining. The wider confirmation check had similar scores and required a second segmentation. Mean Dice per damaged photo rose from 60.52% to 60.90% and from 66.02% to 66.41%. The 95% paired bootstrap intervals for the pooled gains were +0.21 to +0.72 and +0.18 to +0.72 percentage points. The intervals resample complete photos within the good and damaged groups 5,000 times. They do not account for choosing settings on this benchmark or variability from new training starts.

## Reproduction

Use the screw-bag root, the [verified cache](LOCAL_BREAK.md) and separate directories. Repeat each stage at starts 42 and 7. Group the first pair of reports by seed in `normal_parts_outline_edges.json.xz` before the second stage, then the second pair in `normal_parts_bounded_growth.json.xz`.

```sh
python -m normal_parts.outline_edges ROOT CACHE SEED FIRST/SEED.json.xz
python -m normal_parts.bounded_growth ROOT CACHE SEED SECOND/SEED.json.xz
python -m normal_parts.outline_edge_results
python -m normal_parts.repeated_inspector_check SEED ROOT OUTPUT --closed-edges
python -m unittest tests.test_bounded_growth
```

## Can a neural network learn which pixels are missing?

We used isolated bright regions from good training photos as approximate object outlines. We rotated and rescaled each object, sometimes altered its brightness, and distorted the outline. A four-channel convolutional network saw the three color channels and the distorted mask. It predicted only missing pixels. During evaluation we added connected predictions touching the old mask and left the fallback unchanged.

At cutoffs of 0.5, 0.7 and 0.9 the resulting structural Dice was 64.66%, 66.68% and 70.35% at start 42, and 65.61%, 68.19% and 73.51% at start 7. Even the strictest cutoff hurt both runs. The practice task assumes a whole object should be outlined. In real inspections the defect can cover just a fragment. We excluded this model.

Run `python -m normal_parts.outline_delta ROOT CACHE SEED OUTPUT/SEED.json.xz` at each start. Group the results in `normal_parts_outline_delta.json.xz` and run `python -m normal_parts.outline_delta_results`.

## Learning to judge individual boundary changes

We then trained a small network to estimate how much of each candidate addition belongs to the object. Connected bright regions in good training photos supply provisional masks. We perturb their boundaries, run GrabCut and measure the fraction of each proposed addition that repairs the distortion. Inputs describe local brightness, contrast, the size of the change and its distance from the old boundary. A separate network practices removing excess pixels in the same way.

The growth model saw 1,850 and 1,621 proposed additions at the two starts. With a seven-pixel search and a 0.5 cutoff, structural Dice reached 73.47% and 75.94%. Both paired intervals included zero improvement. A three-pixel search with a 0.75 cutoff for trimming alone gave 72.84% and 76.31%, but reduced logical Dice to 96.56% and 96.27%. Some correctly outlined inventory errors include areas that differ in color from the rest of the component. We therefore tested preserving the full warning whenever the earlier composition model flagged an inventory problem.

For each start, repeat the following commands. Group outputs by start in `normal_parts_edge_quality.json.xz` and `normal_parts_edge_trim.json.xz`. The two learned models use normal photos and generated targets. Search widths, cutoffs and the inventory safeguard are human choices informed by this benchmark.

```sh
python -m normal_parts.edge_quality ROOT CACHE SEED GROW/SEED.json.xz
python -m normal_parts.edge_quality ROOT CACHE SEED TRIM/SEED.json.xz --trim
python -m normal_parts.edge_quality_results
python -m normal_parts.repeated_inspector_check SEED ROOT OUTPUT --trim-edges
python -m unittest tests.test_edge_quality
```

## Does the choice of neural training start matter?

We repeated the trimming fits at starts 42 and 7. Both reproduced the original three-pixel, 0.75-cutoff decisions by pixel count on every photo. Then we applied each of four separately trained networks to the two earlier inspectors. The inventory prediction comes from the saved shared composition fit. We added pixels only outside the earlier prediction and removed them only inside. Because the two changes are disjoint, we can calculate their combined overlap from separate counts.

| Earlier inspector | Growth alone | Trim 42 | Trim 7 | Trim 13 | Trim 31 |
|---|---:|---:|---:|---:|---:|
| 42 | 72.96% | 73.27% | 73.20% | 73.26% | 73.12% |
| 7 | 76.12% | 76.86% | 76.80% | 76.92% | 76.89% |

Each cell shows pooled structural Dice. Every trimming fit helped on both saved inspectors. The paired intervals for trimming alone include zero at the first inspector and exclude zero at the second. Much of the variation comes from the earlier stages. The four trimming starts use the same test photos and do not give four independent estimates of generalization.

Run `python -m normal_parts.trim_stability ROOT CACHE normal_parts_trim_stability.json.xz 42 7 13 31` to reproduce the additional fits.

## Complete verification of the growth step

Two complete fits with `--closed-edges` reproduced the expected route and counts of marked, predicted and correctly highlighted pixels on all 682 evaluations. Structural Dice reached 72.96% and 76.12%. There were still 17 and 12 complete misses. Group the two reports by seed in `normal_parts_growth_live.json.xz` and run `python -m normal_parts.growth_progress` to check the results against the earlier masks and recompute the five-product totals.

## Complete verification with learned trimming

Both complete fits with `--trim-edges` matched the expected route and per-photo pixel counts on all 682 evaluations. The predictions below include both boundary steps. They preserve inventory warnings when deciding whether to trim. They still use manually chosen search widths and confidence limits.

| Training start | Logical Dice | Structural Dice | Combined Dice | Mean Dice per damaged photo |
|---|---:|---:|---:|---:|
| 42 | 96.59% | 73.27% | 96.16% | 61.38% |
| 7 | 96.31% | 76.80% | 95.93% | 66.93% |

Relative to the blocked-opening baseline, structural Dice improved by 0.77 and 1.12 percentage points. The respective paired 95% bootstrap intervals were +0.33 to +1.24 and +0.66 to +1.59 points. These are retrospective comparisons. The two runs still missed 17 and 12 of 82 damaged bags and flagged 5 and 6 of 122 good bags. The updated outlines do not resolve complete misses.

Group both reports by seed in `normal_parts_trim_live.json.xz`. Run `python -m normal_parts.trim_progress` to verify the two stages, compare the inventory safeguard, check the extra starts and recompute the [five-product comparison](FIVE_PRODUCT_PROGRESS.md). Only the screw-bag path was retrained here.
